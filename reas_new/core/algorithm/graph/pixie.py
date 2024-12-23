import copy
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.preprocessing import LabelEncoder
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.commons.graph_commons import Graph, Node
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
import src.PurchaseAnalytics.reas_new.core.utils.constants as const
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput



class Pixie(Abstract):
    def __init__(self,
                 random_walk_depth: int = const.DEPTH,
                 n_epochs: int = const.N_EPOCHS,
                 positive_edge_bias: float = const.HIGHER_WEIGHT,
                 negative_edge_bias: float = const.LOWER_WEIGHT,
                 user_id_column: str = const.REAS_USER_ID_COLUMN,
                 product_id_column: str = const.REAS_PRODUCT_ID_COLUMN,
                 transaction_date_column: str = const.REAS_TRANSACTION_DATE_COLUMN,
                 recommendation_type: str = const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
                 is_personalised: bool = const.USE_ENCODING):
        """
                    Pixie: A modified random walk based algorithm for 'customer who bought also bought' and 'frequently bought together' recommendations.

                    Parameters:

                    Dataset Requirements in reas_split_output
                    - transaction dataset - containing user_id (str) and product_id(str).
                    - user dataset (optional)- containing user_id (str) and relevant attributes
                    - product dataset (optional)- containing product_id (str) and relevant attributes

                    Model Parameters
                    - user_id_column - unique column name of the user_dataset
                    - product_id_column - unique column name of the product_dataset
                    - transaction_date_column - unique column name of the transaction dataset
                    - random_walk_depth (int, optional): Number of steps to take in each random walk.
                    - n_epochs (int, optional): Maximum Number of steps for random walk process
                    - positive_edge_bias (float, optional): Higher weight to be given to the graph edge for biasing the edge
                    - negative_edge_bias (float, optional):  Lower weight to be given to the graph edge for biasing the edge
                    - recommendation_type (str, optional): Type of prediction to be made - "cwbab" for customer who bought also bought and "fbt" for frequently bought together.
                    - is_personalised (bool, optional): True , if we have to use encoding of user features , otherwise False.

                    Prediction Parameters
                    - y (list) : List of user_id and product_id list[0] = user_id, list[1] = product_id.
                    - top_k (int): The number of top predictions to retrieve for each user.
                    - is_bulk_recommendation (bool): True , if bulk predict has to be done otherwise , False.
                    - is_consumed_products_to_be_recommended (bool): True if last bought products by the customer can be shown in recommendations, Otherwise False.

                    Methods:
                    - pre_process(input_processor, reas_split_output): Pre-process the data for pixie model
                    - train(): Train the model with the provided data.
                    - predict(prediction_input_data, top_k, bulk, consumed_products_to_be_shown): Make top K predictions for the given user.
                    - retrain() : Retrain the model.
                    """

        super().__init__()
        self.graph = Graph()
        self.product_recommendations = None
        self.__validate_parameters(user_id_column,
                                   product_id_column,
                                   transaction_date_column,
                                   random_walk_depth,
                                   n_epochs,
                                   positive_edge_bias,
                                   negative_edge_bias,
                                   recommendation_type, is_personalised)
        self.user_encoder = LabelEncoder()
        self.product_encoder = LabelEncoder()
        self.max_degree = None
        self.pre_processed_data = None
        self.summary_results = []

    def pre_process(self, processed_input: InputProcessor,
                    splitted_input: SplittedInput):
        """
        Pre-process the data for the Pixie model.

        Parameters:
        ----------
        processed_input : InputProcessor
            The processed input data.
        splitted_input : SplittedInput
            The splitted input data containing train and test splits.

        Returns:
        -------
        Pixie
            The instance of the Pixie class with pre-processed data.
        """
        if self.recommendation_type == const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
            transaction_data = copy.deepcopy(splitted_input.customer_who_bought_also_bought.train_split.transaction_data)
            user_data = copy.deepcopy(splitted_input.customer_who_bought_also_bought.train_split.user_data)
            product_data = copy.deepcopy(splitted_input.customer_who_bought_also_bought.train_split.product_data)

        elif self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name:
            transaction_data = copy.deepcopy(splitted_input.frequently_bought_together.train_split.transaction_data)
            user_data = copy.deepcopy(splitted_input.frequently_bought_together.train_split.user_data)
            product_data = copy.deepcopy(splitted_input.frequently_bought_together.train_split.product_data)

        else:
            raise ValueError("Type of recommendation must be 'fbt' or 'cwbab'.")

        if not isinstance(transaction_data, pd.DataFrame):
            raise ValueError("Transaction Data is not in Pandas Dataframe format")

        if not self.__validate_transaction_data(transaction_data):
            raise ValueError(
                "Transaction data is either empty , or in the wrong data format , "
                "or does not contain user id and product id columns.")

        if user_data is None or product_data is None:
            merged_df = transaction_data
            merged_df[const.USER_FEATURES_COLUMN] = None
            merged_df[const.PRODUCT_FEATURES_COLUMN] = None

        elif self.__validate_product_data(product_data) and self.__validate_user_data(user_data):
            user_columns = [col for col in user_data.columns if col != self.user_id_column]
            if len(user_columns) > 0:
                user_data[const.USER_FEATURES_COLUMN] = user_data[user_columns].apply(list, axis=1)
            else:
                user_data[const.USER_FEATURES_COLUMN] = None
            user_features = user_data[[self.user_id_column, const.USER_FEATURES_COLUMN]].copy()

            product_columns = [col for col in product_data.columns if col != self.product_id_column]
            if len(product_columns) > 0:
                product_data[const.PRODUCT_FEATURES_COLUMN] = product_data[product_columns].apply(list, axis=1)
            else:
                product_data[const.PRODUCT_FEATURES_COLUMN] = [[] for _ in range(len(product_data))]
            product_features = product_data[[self.product_id_column, const.PRODUCT_FEATURES_COLUMN]].copy()

            if self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name:
                transaction_data[self.timestamp_column] = pd.to_datetime(transaction_data[self.timestamp_column])
                transaction_data.sort_values(by=[self.user_id_column, self.timestamp_column], inplace=True)
                transaction_data[const.TIME_DIFFERENCE_COLUMN] = transaction_data.groupby(self.user_id_column)[
                    self.timestamp_column].transform(lambda x: x - x.iloc[0])
                transaction_data = transaction_data[transaction_data[const.TIME_DIFFERENCE_COLUMN] <= pd.Timedelta(days=1)]
                transaction_data.reset_index(drop=True, inplace=True)

            merged_df = pd.merge(transaction_data, user_features, left_on=self.user_id_column,
                                 right_on=self.user_id_column, how='left')
            merged_df = pd.merge(merged_df, product_features, left_on=self.product_id_column,
                                 right_on=self.product_id_column, how='left')

            self.pre_processed_data = merged_df
            self.max_degree = self.__return_max_node_degree()

        else:
            raise ValueError("Invalid input user data or product data.")

        return self
    
    def train(self, processed_input: InputProcessor,
              splitted_input: SplittedInput):
        """
        Train the model with the provided data.

        Parameters:
        ----------
        processed_input : InputProcessor
            The processed input data.
        splitted_input : SplittedInput
            The splitted input data containing train and test splits.

        Returns:
        -------
        Pixie
            The instance of the Pixie class after training.
        """
        try:
            pre_processed_data = self.pre_processed_data
            self.max_degree = self.__return_max_node_degree()

            for _, row in pre_processed_data.iterrows():
                if self.is_personalised:
                    if row[const.PRODUCT_FEATURES_COLUMN] is None:
                        product_features_list = []
                    else:
                        product_features_list = row[[const.PRODUCT_FEATURES_COLUMN]].to_list()[0]
                    if row[const.USER_FEATURES_COLUMN] is None:
                        user_features_list = []
                    else:
                        user_features_list = row[[const.USER_FEATURES_COLUMN]].to_list()[0]
                    encoded_user_list = self.user_encoder.fit_transform(user_features_list)
                    encoded_product_list = self.product_encoder.fit_transform(product_features_list)
                else:
                    encoded_product_list = []
                    encoded_user_list = []
                user_id = row[const.REAS_USER_ID_COLUMN]
                product_id = row[const.REAS_PRODUCT_ID_COLUMN]
                user_node = Node(user_id, const.USER_NODE_TYPE, encoded_user_list)
                product_node = Node(product_id, const.PRODUCT_NODE_TYPE, encoded_product_list)
                if user_node not in self.graph.user_nodes:
                    self.graph.add_node(user_node)
                if product_node not in self.graph.product_nodes:
                    self.graph.add_node(product_node)
                self.graph.add_edge(user_node, product_node)

            return self
        except Exception as e:
            raise ValueError(f"Exception occurred during Training: {e}")

    def predict(self,
                prediction_input: PredictionInput,
                top_k: int = const.NUMBER_OF_RECOMMENDATIONS_TO_BE_RETURNED,
                is_consumed_products_to_be_recommended: bool = True):
        """
        Make top K predictions for the given user.

        Parameters:
        ----------
        prediction_input : PredictionInput
           The input data for prediction containing user IDs and last bought products.
        top_k : int, optional
           The number of top predictions to retrieve for each user (default is const.NUMBER_OF_RECOMMENDATIONS_TO_BE_RETURNED).
        is_consumed_products_to_be_recommended : bool, optional
           True if last bought products by the customer can be shown in recommendations, otherwise False (default is True).

        Returns:
        -------
        List
           A list of product recommendations.
        """
        try:
            self.summary_results = []
            user_ids = prediction_input.get_user_id()
            last_buy_ids = prediction_input.get_last_buy_id()
            input_product_weight_json_list = prediction_input.get_last_bought_products_with_weights()
            input_user_node = []
            input_product_nodes = []

            if last_buy_ids is None:
                raise ValueError("Input product id list is None.")

            if (self.recommendation_type == const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name or
                    (self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name
                     and self.is_personalised)):
                if user_ids is None:
                    raise ValueError("Input user id list is None")

                if len(user_ids) > 0:
                    for user_id in user_ids:
                        embed = self.__get_embedding(user_id, const.USER_NODE_TYPE)
                        user_node = Node(user_id, const.USER_NODE_TYPE, embed)
                        input_user_node.append(user_node)

                if len(input_user_node) == 0:
                    raise ValueError("User nodes not found. Input User node list is empty.")

            self.product_recommendations = []

            if ((self.recommendation_type == const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name or
                    (self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name and self.is_personalised == True)) and
                    len(user_ids) != len(last_buy_ids)):
                raise ValueError("Length of input user id list and length of last buy id list does not match.")

            for id in last_buy_ids:
                node = Node(id, const.PRODUCT_NODE_TYPE, self.__get_embedding(id, const.PRODUCT_NODE_TYPE))
                product_nodes_json = {node: const.DEFAULT_WEIGHT_LAST_BUY_ID}
                input_product_nodes.append(product_nodes_json)

            if input_product_weight_json_list is not None:
                if (len(input_product_weight_json_list) >= 0 and
                        len(input_product_weight_json_list) == len(last_buy_ids)):
                    for idx in range(0, len(input_product_nodes)):
                        product_nodes_json = input_product_nodes[idx]
                        json = input_product_weight_json_list[idx]
                        for product_id, weight in json.items():
                            embed = self.__get_embedding(product_id, const.PRODUCT_NODE_TYPE)
                            product_node = Node(product_id, const.PRODUCT_NODE_TYPE, embed)
                            product_nodes_json[product_node] = weight
                        input_product_nodes[idx] = product_nodes_json
                else:
                    raise ValueError("Input product-weight json list does not contain same "
                                     "number of entries as the number of last buy ids.")

            if len(input_product_nodes) == 0 or input_product_nodes is None:
                raise ValueError("Product nodes not found. Input Product node list is empty.")

            else:
                for idx in range(0, len(input_product_nodes)):
                    product_json = input_product_nodes[idx]
                    if self.recommendation_type == const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
                        user_node = input_user_node[idx]
                    else:
                        user_node = None
                    self.product_recommendations.append(self.__get_recommendation(
                        user_node, product_json,
                        top_k, is_consumed_products_to_be_recommended))

            return self.product_recommendations
        except Exception as e:
            raise ValueError(f"Exception occurred during Predict - {e}.")

    def retrain(self):
        return self.train()

    def __get_recommendation(self,
                             user_node,
                             product_node_json,
                             top_k,
                             is_consumed_products_to_be_recommended):
        """
        Get recommendations for a given user and product.

        Parameters:
        - user_node: User node for recommendation.
        - product_node_json: Product node JSON for recommendation.
        - top_k: Number of top recommendations to return.
        - is_consumed_products_to_be_recommended: True if consumed products can be recommended.

        Returns:
        - top_recommendations_value: List of top product recommendations.
        """
        degree_of_product_pin = [len(self.graph.edges[node]) for node, _ in product_node_json.items()]
        max_degree = self.__return_max_node_degree()
        scaling_factor = [degree / max_degree for degree in degree_of_product_pin]

        last_bought_product = None
        last_bought_product_weight = 0

        products_bought = self.graph.edges[user_node]
        agg_embed = []

        for product in products_bought:
            agg_embed.append(product.embed)

        agg_embed = np.mean(agg_embed, axis=0)

        all_recommendations = defaultdict(float)
        for node_weight, scaling_fac in zip(product_node_json.items(), scaling_factor):
            p_node = node_weight[0]
            weight = node_weight[1]
            if last_bought_product_weight < weight:
                last_bought_product = p_node
                last_bought_product_weight = weight

            if self.is_personalised:
                weight_fn = lambda node, neighbor: self.positive_edge_bias \
                    if (neighbor.node_type == const.USER_NODE_TYPE and len(user_node.embed) == len(neighbor.embed)
                        and np.dot(user_node.embed, neighbor.embed) > const.SIMILARITY_THRESHOLD) else (
                    self.negative_edge_bias if neighbor.node_type == const.PRODUCT_NODE_TYPE and
                                               len(agg_embed) == len(neighbor.embed) and
                                          np.dot(agg_embed,neighbor.embed) > const.SIMILARITY_THRESHOLD
                    else self.negative_edge_bias)
            else:
                weight_fn = lambda node, neighbor: self.positive_edge_bias

            if self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name and not self.is_personalised:
                is_consumed_products_to_be_recommended = True

            number_of_customer_bought_product = len(self.graph.edges[p_node])
            number_of_customer_bought_product *= 0.6 if number_of_customer_bought_product > 10000 \
                else number_of_customer_bought_product
            depth = weight * scaling_fac * number_of_customer_bought_product

            query_recommendations = self.__perform_random_walk(
                p_node,
                weight_fn,
                depth
            )
            for key, value in query_recommendations.items():
                all_recommendations[key] += value ** 0.5

        if is_consumed_products_to_be_recommended:
            recommendations_nodes = sorted(
                [(k, int(v)) for k, v in all_recommendations.items() if
                 k != last_bought_product and k.node_type == const.PRODUCT_NODE_TYPE],
                key=lambda x: x[1],
                reverse=True
            )
        else:
            consumed_products = self.graph.edges[user_node]
            recommendations_nodes = sorted(
                [(k, int(v)) for k, v in all_recommendations.items() if
                 k not in consumed_products and k.node_type == const.PRODUCT_NODE_TYPE],
                key=lambda x: x[1],
                reverse=True)

        if self.recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name:
            recommendations_nodes = recommendations_nodes[:top_k]
            similarity_scores = {}
            for node, _ in recommendations_nodes:
                score = np.dot(node.embed, last_bought_product.embed)
                similarity_scores[node] = score

            recommendations_nodes = sorted(
                similarity_scores.items(), key=lambda x: x[1], reverse=True
            )

        top_recommendations_value = [node.value for node, _ in recommendations_nodes[:top_k]]

        self.summary_results.append({tup[0].value: tup[1] for tup in recommendations_nodes[:5]})
        return top_recommendations_value

    def __get_embedding(self,
                        id,
                        node_type):
        """
        Get embedding for a given ID and node type.

        Parameters:
        - id: ID of the node.
        - node_type: Type of the node.

        Returns:
        - embed: Embedding of the node.
        """
        if node_type == const.PRODUCT_NODE_TYPE:
            embed=self.__get_product_embedding(id)
        else:
            embed=self.__get_user_embedding(id)
        return embed

    def __get_product_embedding(self,
                                id):
        """
        Get embedding for a given product ID.

        Parameters:
        - id: Product ID.

        Returns:
        - embed: Embedding of the product.
        """
        if self.is_personalised:
            embed = self.product_encoder.fit_transform(
                self.pre_processed_data[const.PRODUCT_FEATURES_COLUMN]
                [self.pre_processed_data[const.REAS_PRODUCT_ID_COLUMN] == id].tolist()[0])
        else:
            embed = []

        return embed

    def __get_user_embedding(self,
                             id):
        """
        Get embedding for a given user ID.

        Parameters:
        - id: User ID.

        Returns:
        - embed: Embedding of the user.
        """
        if self.is_personalised:
            embed = self.user_encoder.fit_transform(
                self.pre_processed_data[const.USER_FEATURES_COLUMN]
                [self.pre_processed_data[const.REAS_USER_ID_COLUMN] == id].tolist()[0])
        else:
            embed = []

        return embed

    def __perform_random_walk(self,
                              from_node,
                              weight_fun,
                              max_steps):
        """
        Perform a random walk on the graph.

        Parameters:
        - from_node: Starting node of the random walk.
        - weight_fun: Function to calculate edge weights.
        - max_steps: Maximum number of steps for the random walk.

        Returns:
        - dict: Dictionary containing node visits and their counts.
        """
        acc = defaultdict(int)
        steps_acc = 0
        while steps_acc < max_steps:
            walk = self.graph.random_walk(from_node, self.random_walk_depth, weight_fun)
            if not walk:
                return dict(acc)
            for visited in walk:
                acc[visited] += 1
                steps_acc += 1

        return dict(acc)

    def __return_max_node_degree(self):
        """
        Return the maximum degree of the graph nodes.

        Returns:
        - max_edge_count: Maximum degree of the graph nodes.
        """
        max_edge_count = 0
        for node in self.graph.user_nodes:
            edge_count = len(self.graph.edges[node])
            if edge_count > max_edge_count:
                max_edge_count = edge_count
        return max_edge_count

    def __validate_product_data(self,
                                product_data):
        """
        Validate product data.

        Parameters:
        - product_data: Product data to validate.

        Returns:
        - bool: True if product data is valid, False otherwise.
        """
        return (not product_data.empty and
                isinstance(product_data,pd.DataFrame) and self.product_id_column in product_data.columns)

    def __validate_transaction_data(self, transaction_data):
        """
        Validate transaction data.

        Parameters:
        - transaction_data: Transaction data to validate.

        Returns:
        - bool: True if transaction data is valid, False otherwise.
        """
        return (not transaction_data.empty and
                isinstance(transaction_data, pd.DataFrame) and self.product_id_column in transaction_data.columns
                and self.user_id_column in transaction_data.columns)

    def __validate_parameters(self,
                              user_id_column,
                              item_id_column,
                              timestamp_column,
                              depth,
                              n_epochs,
                              higher_weight,
                              lower_weight,
                              recommendation_type,
                              is_personalised):
        """
        Validate model parameters.

        Parameters:
        - user_id_column: User ID column name.
        - item_id_column: Item ID column name.
        - timestamp_column: Timestamp column name.
        - depth: Random walk depth.
        - n_epochs: Number of epochs.
        - higher_weight: Higher weight for biasing edges.
        - lower_weight: Lower weight for biasing edges.
        - recommendation_type: Type of recommendation.
        - is_personalised: True if user features encoding is used, False otherwise.
        """
        if user_id_column is None:
            raise ValueError("User id column is None")
        else:
            self.user_id_column = user_id_column
        if item_id_column is None:
            raise ValueError("Product id column is None")
        else:
            self.product_id_column = item_id_column
        if timestamp_column is None:
            raise ValueError("Timestamp column is None")
        else:
            self.timestamp_column = timestamp_column
        if isinstance(depth, int):
            self.random_walk_depth = depth
        else:
            raise ValueError("Depth must be of int datatype.")
        if isinstance(n_epochs, int):
            self.n_epochs = n_epochs
        else:
            raise ValueError("n_epochs must be of int datatype")
        if isinstance(higher_weight, float):
            self.positive_edge_bias = higher_weight
        else:
            raise ValueError("higher_weight must be of float datatype")
        if isinstance(lower_weight, float):
            self.negative_edge_bias = lower_weight
        else:
            raise ValueError("lower_weight must be of float datatype")
        if recommendation_type is None:
            raise ValueError("Recommendation type is None.")
        else:
            recommendation_type = recommendation_type
            if recommendation_type == const.Recommendation_Feature.FREQUENT_BUY.name or recommendation_type == const.Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
                self.recommendation_type = recommendation_type
            else:
                raise ValueError('Wrong Input Type - Please choose between cwbab and fbt')
        if isinstance(is_personalised, bool):
            self.is_personalised = is_personalised
        else:
            raise ValueError("use_encoding must of bool datatype.")

    def __validate_user_data(self, user_data):
        """
        Validate user data.

        Parameters:
        - user_data: User data to validate.

        Returns:
        - bool: True if user data is valid, False otherwise.
        """
        return (not user_data.empty and isinstance(user_data,pd.DataFrame)
                and self.user_id_column in user_data.columns)
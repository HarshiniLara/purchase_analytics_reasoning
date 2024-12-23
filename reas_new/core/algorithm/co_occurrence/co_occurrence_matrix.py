"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/10/23

"""
from itertools import combinations

import numpy as np
from scipy.sparse import dok_matrix

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor

from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput


class CoOccurrenceMatrix(Abstract):
    """
    A class to create and manage a co-occurrence matrix for product recommendations.

    This class is used to build a co-occurrence matrix based on transaction data, which can
    be used to recommend products that are frequently bought together.

    Attributes:
        model: The trained model (not used in this basic implementation).
        product_id_to_remap_id (dict): A dictionary mapping product IDs to matrix indices.
        pre_processed_data: The pre-processed transaction data grouped by user or transaction.
        unique_products (list): A list of unique product IDs.
        num_products (int): The number of unique products.
        co_purchased_matrix: The co-occurrence matrix (not initialized in the constructor).
        recommendation_type (str): The type of recommendation (e.g., "CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT").
    """

    def __init__(self, recommendation_type=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name):
        """
        Initialize the TransactionBasedCoPurchaseMatrix object
        Attributes:
        co_occurrence (scipy.sparse.dok_matrix): A sparse matrix to store co-purchase counts.
        product_id_to_remap_id (dict): A dictionary to map product IDs to matrix indices.
        """
        super().__init__()
        self.model = None
        self.product_id_to_remap_id = {}
        self.pre_processed_data = None
        self.unique_products = []
        self.num_products = None
        self.co_purchased_matrix = None
        self.recommendation_type = recommendation_type

    def pre_process(self, processed_input, splitted_input):
        """
            Pre-processes the transaction data to prepare for building the co-occurrence matrix.

            This method processes the input transaction data based on the type of recommendation.
            It identifies unique products, maps product IDs to matrix indices, and groups the
            transaction data by user or transaction date.

            Args:
                processed_input: An instance of InputProcessor containing input processing methods.
                splitted_input: An instance of SplittedInput containing split input data.

            Returns:
                self: The instance of the CoOccurrenceMatrix class with pre-processed data.
            """
        transaction_data = processed_input.get_transaction().get_transaction_data().get_dataset()
        if self.recommendation_type == Recommendation_Feature.FREQUENT_BUY.name:
            self.unique_products = transaction_data[constants.REAS_PRODUCT_ID_COLUMN].unique()
            self.product_id_to_remap_id = {product_id: index for index, product_id in enumerate(self.unique_products)}
            self.num_products = len(self.unique_products)
            self.pre_processed_data = transaction_data.groupby(
                [constants.REAS_USER_ID_COLUMN, constants.REAS_TRANSACTION_DATE_COLUMN])

        elif self.recommendation_type == Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
            self.unique_products = transaction_data[constants.REAS_PRODUCT_ID_COLUMN].unique()
            self.product_id_to_remap_id = {product_id: index for index, product_id in enumerate(self.unique_products)}
            self.num_products = len(self.unique_products)
            self.pre_processed_data = transaction_data.groupby([constants.REAS_USER_ID_COLUMN])
        return self

    def train(self, processed_input: InputProcessor, splitted_input: SplittedInput):
        """
        Train the co-purchase matrix using transaction data.
        Args:
        transaction_data (pd.DataFrame): A DataFrame containing columns-> ['reas_user_id','reas_product_id','reas_transaction_date'].
        Returns:
        self (TransactionCoPurchaseMatrix): The current object contains -> co_occurrence and product_it_to_remap_id.
        """
        print(f"check surya - {self.num_products}, {self.num_products}")
        co_purchased_matrix = dok_matrix((self.num_products, self.num_products), dtype=int)
        for transaction_id, group in self.pre_processed_data:
            purchased_products = group[constants.REAS_PRODUCT_ID_COLUMN].unique()
            # Generate all combinations of purchased products
            product_combinations = combinations(purchased_products, 2)
            for product1, product2 in product_combinations:
                # Get the indices of products in the unique_products list
                remap_id1 = self.product_id_to_remap_id[product1]
                remap_id2 = self.product_id_to_remap_id[product2]

                # Increment the co-purchase count in the matrix
                co_purchased_matrix[remap_id1, remap_id2] += 1
                co_purchased_matrix[remap_id2, remap_id1] += 1
        self.model = co_purchased_matrix
        return self

    def retrain(self) -> None:
        """
        Re-Train the co-purchase matrix using transaction data.
        Args:
        transaction_data (pd.DataFrame): A DataFrame containing columns-> ['reas_user_id','reas_product_id','reas_transaction_date'].
        Returns:
        self (TransactionBasedCoPurchaseMatrix): The current object contains -> co_occurrence and product_it_to_remap_id.
        """
        transaction_data = self.get_transaction().get_transaction_data().get_dataset()
        for transaction_id, group in transaction_data.groupby(
                [constants.REAS_USER_ID_COLUMN, constants.TRANSACTION_DATE_COLUMN]):
            purchased_products = group[constants.REAS_PRODUCT_ID_COLUMN].unique()

            # Generate all combinations of purchased products
            product_combinations = combinations(purchased_products, 2)

            for product1, product2 in product_combinations:
                # Get the indices of products in the unique_products list
                if product1 not in self.product_id_to_remap_id.keys():
                    # if the product is new, add remap_id for the product and increase the size of co-purchased matrix.
                    self.product_id_to_remap_id[product1] = list(self.product_id_to_remap_id.values())[-1] + 1
                    new_size = len(self.product_id_to_remap_id)
                    new_copurchased_matrix = dok_matrix((new_size, new_size), dtype=int)
                    for (i, j), value in self.model.items():
                        new_copurchased_matrix[(i, j)] = value
                    self.model = new_copurchased_matrix

                if product2 not in self.product_id_to_remap_id.keys():
                    # if the product is new, add remap_id for the product and increase the size of co-purchased matrix.
                    self.product_id_to_remap_id[product2] = list(self.product_id_to_remap_id.values())[-1] + 1
                    new_size = len(self.product_id_to_remap_id)
                    new_copurchased_matrix = dok_matrix((new_size, new_size), dtype=int)
                    for (i, j), value in self.model.items():
                        new_copurchased_matrix[(i, j)] = value
                    self.model = new_copurchased_matrix

                remap_id1 = self.product_id_to_remap_id[product1]
                remap_id2 = self.product_id_to_remap_id[product2]

                # Increment the co-purchase count in the matrix
                self.model[remap_id1, remap_id2] += 1
                self.model[remap_id2, remap_id1] += 1  # Since co-purchase is symmetric, increment both entries

    def predict(
            self,
            prediction_input: PredictionInput,
            num_recommendations: int = 2,
            copurchase_freq_required: bool = False,
            bulk: bool = True,
            is_product_row_required: bool = False
    ):
        """
        Predict co-purchased products for a given product and their co-purchase frequencies.

        Args:
        product_id (int or str): The ID of the target product.
        num_recommendations (int, optional): The number of recommended products to return. Default is 5.

        Returns:
        dict: A dictionary containing recommended product IDs as keys and their co-purchase frequencies as values.
        """
        last_buy_product_id = prediction_input.get_last_buy_id()
        if bulk:
            if isinstance(last_buy_product_id, str):
                raise Exception('Provide list of product ids.')
            return self.bulk_predict(last_buy_product_id, num_recommendations, copurchase_freq_required, is_product_row_required)
        else:
            if isinstance(last_buy_product_id, list):
                if len(last_buy_product_id) > 1:
                    raise Exception('Use bulk prediction..')
            return self.single_predict(last_buy_product_id[0], num_recommendations, copurchase_freq_required, is_product_row_required)

    def single_predict(self, product_id, num_recommendations, co_purchase_freq_required, is_product_row_required=False):
        """
            Predicts co-purchased products for a single product.

            This method retrieves the co-purchase frequency data for a given product from the model,
            sorts the products based on co-purchase frequency in descending order, and returns
            the top recommended products along with their frequencies if required.

            Args:
                product_id (int): The ID of the product for which recommendations are needed.
                num_recommendations (int): The number of recommended products to return.
                co_purchase_freq_required (bool): If True, includes the co-purchase frequencies in the recommendations.

            Returns:
                list or dict: A list of recommended product IDs or a dictionary with recommended product IDs
                              as keys and their co-purchase frequencies as values if `co_purchase_freq_required` is True.
            """
        # Get the row corresponding to the target product in the co-purchase matrix
        product_row = self.model.toarray()[self.product_id_to_remap_id[product_id]]
        # Sort the product indices in descending order based on co-purchase frequency
        similar_product_indices = np.argsort(product_row)[::-1]
        # Get the recommended product indices and their frequencies
        recommended_indices = similar_product_indices[:num_recommendations]
        recommended_frequencies = product_row[recommended_indices]
        # Map remap IDs back to the original product IDs
        remap_id_to_product_id = {v: k for k, v in self.product_id_to_remap_id.items()}
        recommended_products = [remap_id_to_product_id[id_] for id_ in recommended_indices]
        # Create a dictionary with recommended products and their frequencies
        if co_purchase_freq_required:
            recommended_products = dict(zip(recommended_products, recommended_frequencies))
            if is_product_row_required:
                recommended_products = (recommended_products, np.sort(product_row)[-5:].tolist())
        return recommended_products

    def bulk_predict(self, product_ids, num_recommendations, co_purchase_freq_required, is_product_row_required=False):
        """
            Predicts co-purchased products for multiple products.

            This method iterates over a list of product IDs, calls `single_predict` for each product,
            and collects the recommendations for all products.

            Args:
                product_ids (list of int): A list of product IDs for which recommendations are needed.
                num_recommendations (int): The number of recommended products to return for each product.
                co_purchase_freq_required (bool): If True, includes the co-purchase frequencies in the recommendations.

            Returns:
                list: A list of recommendations where each element corresponds to the recommendations for a product
                      in the input list. Each element is either a list of recommended product IDs or a dictionary
                      with recommended product IDs as keys and their co-purchase frequencies as values if
                      `co_purchase_freq_required` is True.
            """
        results = []
        for product_id in product_ids:
            results.append(self.single_predict(product_id, num_recommendations, co_purchase_freq_required, is_product_row_required))
        return results

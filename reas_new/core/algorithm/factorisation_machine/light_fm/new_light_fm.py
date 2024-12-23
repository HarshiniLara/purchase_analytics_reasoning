from typing import List, Any
from lightfm import LightFM
from lightfm.evaluation import auc_score, precision_at_k, recall_at_k
from scipy.sparse import csr_matrix, hstack
from scipy.sparse import eye
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np


class Light_FM:
    """
    LightFM is a Python wrapper of a number of popular recommendation algorithms for both implicit and explicit feedback.
    It also makes it possible to incorporate both item and user metadata into the traditional matrix factorization algorithms.

    """

    def __init__(self, td_uid_column: str, td_pid_column: str, ud_uid_column: str, pd_pid_column: str,
                 no_components: int = 10, n: int = 10, learning_schedule: str = 'adagrad', loss: str = 'logistic',
                 learning_rate: float = 0.05, item_alpha: float = 0.0, user_alpha: float = 0.0,
                 train_split_ratio: float = 0.8):
        """
        Hybrid Matrix Factorization (HMF) model constructor.

        Parameters:
        - user_features_df (pd.DataFrame): DataFrame containing user features.
        - item_features_df (pd.DataFrame): DataFrame containing item features.
        - transaction_df (pd.DataFrame): DataFrame containing user-item transactions.
        - column_mapping (dict) : The respective column names of users and items in different datasets.
        - no_components (int, optional): The dimensionality of the feature latent embeddings.
        - n (int, optional): For k-OS training, the maximum number of positives sampled for each update.
        - learning_schedule (str, optional): One of ('adagrad', 'adadelta'). Specifies the learning rate schedule.
        - loss (str, optional): One of ('logistic', 'bpr', 'warp', 'warp-kos'). Specifies the loss function.
        - learning_rate (float, optional): Initial learning rate for the adagrad learning schedule.
        - item_alpha (float, optional): L2 penalty on item features.
        - user_alpha (float, optional): L2 penalty on user features.
        - train_split_ratio (float, optional): Ratio of transactional data to be used for training.
        """
        self.no_components = no_components
        self.n = n
        self.learning_schedule = learning_schedule
        self.loss = loss
        self.learning_rate = learning_rate
        self.item_alpha = item_alpha
        self.user_alpha = user_alpha
        self.user_features_df = None
        self.item_features_df = None
        self.train_split_ratio = train_split_ratio
        self.transaction_df = None
        self.interaction_matrix = None
        self.user_features = None
        self.item_features = None
        self.model = None
        self.user_mapping = None
        self.item_mapping = None
        self.train_matrix = None
        self.test_matrix = None
        self.evaluation_metrics = None
        self.user_feature_length = 0
        self.user_column = td_uid_column
        self.product_column = td_pid_column
        self.ud_user_column = ud_uid_column
        self.pd_product_column = pd_pid_column

    def __validate_data_integrity(self) -> bool:
        """
        Validate the integrity of transaction data, item features, and user features.

        Returns:
        - bool: True if the data is valid, False otherwise.
        """
        # Check if transaction data is present
        if self.transaction_df is None or not isinstance(self.transaction_df, pd.DataFrame):
            raise ValueError("Transaction data is missing or not a pandas DataFrame.")

        # Check if transaction data is empty
        if self.transaction_df.empty:
            raise ValueError("Transaction data is empty.")

        # Check if required columns are present in transaction data
        required_columns = [self.user_column, self.product_column]
        for col in required_columns:
            if col not in self.transaction_df.columns:
                raise ValueError(f"Missing required column in transaction data: {col}")

        for col in required_columns:
            if self.transaction_df[col].isnull().any():
                raise ValueError(f"Column '{col}' in interaction dataset should not contain null values.")

        # Check item features integrity
        if self.item_features_df is not None and not self.item_features_df.empty:
            item_ids_transaction = set(self.transaction_df[self.product_column].unique())
            item_ids_features = set(self.item_features_df[self.pd_product_column].unique())

            if not item_ids_transaction.issubset(item_ids_features):
                raise ValueError("Not all items in the transaction data are present in item features.")
            for col in self.item_features_df.columns:
                if self.item_features_df[col].isnull().any():
                    raise ValueError(f"Column '{col}' in item features dataset should not contain null values.")

        # Check user features integrity
        if self.user_features_df is not None and not self.user_features_df.empty:
            self.user_feature_length = len(self.user_features_df.columns) - 1
            user_ids_transaction = set(self.transaction_df[self.user_column].unique())
            user_ids_features = set(self.user_features_df[self.ud_user_column].unique())

            if not user_ids_transaction.issubset(user_ids_features):
                raise ValueError("Not all users in the transaction data are present in user features.")
            for col in self.user_features_df.columns:
                if self.user_features_df[col].isnull().any():
                    raise ValueError(f"Column '{col}' in user features dataset should not contain null values.")

        return True

    def __preprocess_data(self):
        """
        Preprocesses the input data and constructs the interaction matrix, user features, and item features.
        """
        try:
            if self.user_features_df is not None and not self.user_features_df.empty:
                users_unique = self.user_features_df[[self.ud_user_column]].drop_duplicates()
                self.user_mapping = {user: idx for idx, user in enumerate(users_unique[self.ud_user_column].unique())}

                self.user_features_df[self.ud_user_column] = self.user_features_df[self.ud_user_column].apply(
                    lambda x: self.user_mapping[x])
                self.user_features_df.set_index(self.ud_user_column, inplace=True)
                self.user_features = hstack(
                    [csr_matrix(self.user_features_df.values.astype(float)), eye(len(self.user_mapping.values()), format='csr')],
                    format='csr')

            if self.item_features_df is not None and not self.item_features_df.empty:
                items_unique = self.item_features_df[[self.pd_product_column]].drop_duplicates()
                self.item_mapping = {item: idx for idx, item in enumerate(items_unique[self.pd_product_column].unique())}

                self.item_features_df[self.pd_product_column] = self.item_features_df[self.pd_product_column].apply(
                    lambda x: self.item_mapping[x])
                self.item_features_df.set_index(self.pd_product_column, inplace=True)
                self.item_features = hstack(
                    [csr_matrix(self.item_features_df.values.astype(float)), eye(len(self.item_mapping.values()), format='csr')],
                    format='csr')

            if self.item_features is None:
                items_unique = self.transaction_df[[self.product_column]].drop_duplicates()
                self.item_mapping = {item: idx for idx, item in enumerate(items_unique[self.product_column].unique())}
                self.item_features = eye(len(self.item_mapping.values()), format='csr')

            if self.user_features is None:
                users_unique = self.transaction_df[[self.user_column]].drop_duplicates()
                self.user_mapping = {user: idx for idx, user in enumerate(users_unique[self.user_column].unique())}
                self.user_features = eye(len(self.user_mapping.values()), format='csr')

            user_indices = self.transaction_df[self.user_column].map(self.user_mapping)
            item_indices = self.transaction_df[self.product_column].map(self.item_mapping)

            data = np.ones_like(user_indices)

            self.interaction_matrix = csr_matrix((data, (user_indices, item_indices)),
                                                 shape=(len(self.user_mapping), len(self.item_mapping)))
        except KeyError as e:
            raise Exception(f"Error occurred during data preprocessing: {str(e)}")

    def fit(self, user_features: pd.DataFrame, item_features: pd.DataFrame, transactions: pd.DataFrame):
        """
        Trains the Hybrid Matrix Factorization model.
        """
        try:
            self.user_features_df = user_features
            self.item_features_df = item_features
            self.transaction_df = transactions
            if self.__validate_data_integrity():
                self.__preprocess_data()
                self.model = LightFM(no_components=self.no_components, n=self.n,
                                     learning_schedule=self.learning_schedule,
                                     loss=self.loss, learning_rate=self.learning_rate,
                                     item_alpha=self.item_alpha, user_alpha=self.user_alpha)

                self.train_matrix, self.test_matrix = train_test_split(self.interaction_matrix,
                                                                       train_size=self.train_split_ratio)

                self.model.fit(self.train_matrix, user_features=self.user_features,
                               item_features=self.item_features, epochs=20)

        except Exception as e:
            raise Exception(f"Error occurred during model training: {str(e)}")

    def __getPrediction(self, user: int, features: list = None) -> List[Any]:
        """
        Generates predictions for a user or user with additional features.

        Parameters:
        - user (int): User ID.
        - features (list, optional): List of features for the new users. Prediction for users present in training doesn't require features.

        Returns:
        - np.ndarray: Array of predicted scores for items.
        """
        try:
            bought_products = None
            if features:
                if len(features) != self.user_feature_length:
                    raise ValueError(
                        "ValueError: Input user features length does not match the trained user features. Ensure that the prediction input aligns with the training data's format and dimensionality.")
                user_mapped = 0
                user_features_input = csr_matrix([features])

            elif user in self.user_mapping.keys():
                user_mapped = self.user_mapping[user]
                user_features_input = self.user_features
                bought_mapped_products = list(self.interaction_matrix.getrow(user_mapped).nonzero()[1])
                bought_products = [item_unmapped for item_unmapped, item_mapped in self.item_mapping.items() if
                                   item_mapped in bought_mapped_products]

            else:
                raise Exception("User features required for unseen users during training")

            predictions = np.array(list(self.item_mapping.keys()))[np.argsort(
                self.model.predict(user_mapped, list(self.item_mapping.values()), user_features=user_features_input,
                                   item_features=self.item_features))[::-1]].tolist()
            if bought_products:
                predictions = [item for item in predictions if item not in bought_products]

            return predictions

        except Exception as e:
            raise Exception(f"Error occurred during prediction: {str(e)}")

    def get_evaluation_metrics(self):
        """
        Evaluates the Hybrid Matrix Factorization model and computes evaluation metrics.
        """
        try:
            self.evaluation_metrics = {
                "auc_score": float(round(auc_score(self.model, self.test_matrix, self.train_matrix,
                                             user_features=self.user_features,
                                             item_features=self.item_features,
                                             check_intersections=False).mean(), 3)),
                "precision_score": float(round(
                    precision_at_k(self.model, self.test_matrix, self.train_matrix,
                                   k=5,
                                   user_features=self.user_features,
                                   item_features=self.item_features,
                                   check_intersections=False).mean(), 3)),
                "recall_score": float(round(
                    recall_at_k(self.model, self.test_matrix, self.train_matrix, k=5,
                                user_features=self.user_features,
                                item_features=self.item_features,
                                check_intersections=False).mean(), 3))}
            return self.evaluation_metrics

        except Exception as e:
            raise Exception(f"Error occurred during evaluation: {str(e)}")

    def predict(self, prediction_input, top_k):
        """
        Perform bulk predictions for multiple users based on their input features.

        Parameters:
        - prediction_input (list): A list of dictionaries where each dictionary contains 'user' and 'features'.
                                  Example: [{'user': 'user1', 'features': [1, 2, 3]}, {'user': 'user2', 'features': [4, 5, 6]}]
        - top_k (int): The number of top predictions to retrieve for each user.

        Returns:
        - output (dict): A dictionary where keys are user_ids, and values are lists of top_k predictions.
                         Example: {'user1': [prediction1, prediction2], 'user2': [prediction3, prediction4]}
                         An empty dictionary is returned if prediction_input is None or an empty dictionary.
        """
        if prediction_input is None or prediction_input == {}:
            return pd.DataFrame({"reas_user_id": [], 'reas_recommended_products': []})

        output = {}

        for user_dict in prediction_input:
            user_id = str(user_dict['user'])
            features = user_dict['features']

            predictions = self.__getPrediction(0, features)[:top_k]

            output[user_id] = predictions
        keys = output.keys()
        values = list(output.values())
        output_df = pd.DataFrame({"reas_user_id": keys, 'reas_recommended_products': values})
        output_df['reas_user_id'] = output_df['reas_user_id'].astype(int)
        # output_dict = output_df.to_dict(orient='list')

        return output_df

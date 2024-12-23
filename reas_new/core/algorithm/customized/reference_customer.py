import numpy as np
import pandas as pd

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.data.dataset import Dataset
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.transaction import Transaction
from src.PurchaseAnalytics.reas_new.core.utils import constants

from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput


class ReferenceCustomer(Abstract):
    """
    Algorithm to find the reference customer for the given customer using inverted index dictionary
    """

    def __init__(self):
        super().__init__()
        self.user_inverted_index = None
        self.product_inverted_index = None

    def pre_process(self, *args):
        pass

    def preprocess_user_df(self, df):
        # Step 1: Remove 'reas_user_id' column temporarily
        user_id_column = df.pop('reas_user_id')
        print(f" user df shape before preprocessing - {df.shape}\n {df.columns.tolist()}")

        # Step 2: Drop columns with more than 50% missing values (except user_id)
        threshold = len(df) * 0.5
        df = df.dropna(thresh=threshold, axis=1)

        # Step 3: Drop columns where all values are unique (excluding NaN values)
        # Explanation: Drop columns where number of unique values (excluding NaNs) equals the number of non-null rows
        unique_threshold = 0.95
        cols_to_drop = [col for col in df.columns if
                        df[col].nunique(dropna=True) / len(df[col].dropna()) >= unique_threshold]
        df.drop(columns=cols_to_drop, inplace=True)

        # Step 4: Drop columns where all values are the same (except user_id)
        # Explanation: Check if all values are the same across all rows
        df = df.loc[:, ((df != df.iloc[0]).any())]

        df = df.iloc[:, :constants.USER_COLUMN_COUNT]

        # Step 5: Add back the 'reas_user_id' column
        df['reas_user_id'] = user_id_column

        # Final output
        print(f" user df shape after preprocessing {df.shape}\n {df.columns.tolist()}")

        return df

    def train(self, processed_input: InputProcessor):
        user_df = processed_input.get_user().get_dataset()
        transaction_df = processed_input.get_transaction().get_transaction_data().get_dataset()
        if user_df is not None and user_df.shape[1] > 6:
            user_df = self.preprocess_user_df(user_df)
        self.user_inverted_index = self.update_user_inverted_index(user_df)
        self.product_inverted_index = self.update_product_inverted_index(transaction_df)
        return self

    def retrain(self, *args):
        pass

    def update_user_inverted_index(self, user_df: pd.DataFrame):
        """
        method to update user inverted index dictionary
        """
        result = {}
        user_json = list(user_df.to_dict(orient="records"))
        for item in user_json:
            user_id = item.pop(constants.REAS_USER_ID_COLUMN, None)
            for key, val in item.items():
                if not self.is_nan_or_none(val) and not self.is_nan_or_none(user_id):
                    result.setdefault(key, {}).setdefault(val, []).append(user_id)
        return result

    def is_nan_or_none(self, value):
        if isinstance(value, (int, float, np.number)):
            return np.isnan(value)
        if isinstance(value, str):
            return value == 'None' or value == "null" or value.strip() == ''
        return value is None

    def update_product_inverted_index(self, transaction_df):
        """
        method to update product inverted index dictionary
        """
        return transaction_df.groupby(constants.REAS_PRODUCT_ID_COLUMN)[constants.
        REAS_USER_ID_COLUMN].agg(list).reset_index().set_index(constants.
                                                               REAS_PRODUCT_ID_COLUMN)[
            constants.REAS_USER_ID_COLUMN].to_dict()

    def predict(self, prediction_input: PredictionInput):
        reference_customer_prediction_results = []
        user_features = prediction_input.user_features
        recommended_products = prediction_input.recommended_products
        input_user_ids = prediction_input.get_user_id()
        for idx, ref_inp in enumerate(user_features):
            user_id = input_user_ids[idx]
            for product in recommended_products[idx]:
                current_user_product_pair_results = self._get_reference_customers(ref_inp, product, user_id)
                current_user_product_pair_results[constants.REAS_USER_ID_COLUMN] = user_id
                reference_customer_prediction_results.append(current_user_product_pair_results)
        self.post_process_results(reference_customer_prediction_results)
        return reference_customer_prediction_results

    def _get_reference_customers(self, user_info, product, user_id):
        """
        input parameters:
        1.user info :
            - user info dictionary with their attributes
        2.product:
            - recently recommended product
        """
        user_info_length = len(user_info) + 1
        final_result = {constants.REAS_PRODUCT_ID_COLUMN: product,
                        constants.REFERENCE_CUSTOMER_KEY: [],
                        constants.MATCHING_ATTRIBUTES_KEY: [],
                        constants.MATCHING_SCORES_KEY: []}
        similar_users_by_product = self.product_inverted_index.get(product, [])
        similar_users_by_product = [user for user in similar_users_by_product if user != user_id]
        score_reference = {element: 1 for element in similar_users_by_product}

        prediction_result = {
            element: {constants.MATCHING_ATTRIBUTES_KEY: {}} for element in similar_users_by_product
        } if similar_users_by_product else {}
        for key, val in user_info.items():
            matching_ids = []
            if key in self.user_inverted_index and val in self.user_inverted_index[key]:
                matching_ids = self.user_inverted_index[key][val]
            for id in matching_ids:
                if id in prediction_result:
                    prediction_result[id][constants.MATCHING_ATTRIBUTES_KEY][key] = val
                    score_reference[id] += 1
        sorted_by_scores = dict(sorted(score_reference.items(), key=lambda x: x[1], reverse=True)[:3])
        for key, scores in sorted_by_scores.items():
            final_result[constants.REFERENCE_CUSTOMER_KEY].append(key)
            final_result[constants.MATCHING_ATTRIBUTES_KEY].append(
                prediction_result[key][constants.MATCHING_ATTRIBUTES_KEY])
            final_result[constants.MATCHING_SCORES_KEY].append(int(scores / user_info_length * 100))
        return final_result

    def post_process_results(self, reference_customer_prediction_results):
        return [
            item for item in reference_customer_prediction_results
            if item.get('reference_customers') not in (None, [])
        ]

###################################### TESTING ##################################
#
# Create an instance of ReasInput

# user_dataset = pd.DataFrame({"reas_user_id": [10, 20, 30, 40, 50],
#                              "city": ["None", "None", "None", "coimbatore", "chennai"],
#                              "color": [2, 2, 2, 2, 1]})
#
# product_dataset = pd.DataFrame({
#     "quantity": [10, 20, 30, 40, 50],
#     "reas_product_id": ['a', 'z', 'c', 'b', 'd']
# })
#
# # Sample transaction dataset
# transaction_dataset = pd.DataFrame({
#     "reas_user_id": [10, 20, 30, 40, 50],
#     "reas_product_id": ['a', 'z', 'a', 'b', 'a']
# })
#
# training_input = Input()
#
# # Set user data
# user_data = Dataset(dataset=user_dataset, unique_column='reas_user_id')
# training_input.set_user(user_data)
#
# # Set product data
# product_data = Dataset(dataset=product_dataset, unique_column='reas_product_id')
# training_input.set_product(product_data)
#
# # Set transaction data
# transaction_data = Transaction()
# transaction_data.set_user_column('reas_user_id')
# transaction_data.set_product_column('reas_product_id')
# transaction_data.get_transaction_data().set_dataset(transaction_dataset)
# training_input.set_transaction(transaction_data)
#
# print("User Data:\n", training_input.get_user().get_dataset())
# print("Transaction Data:\n", training_input.get_transaction().get_transaction_data().get_dataset())
#
# processed_input = InputProcessor(training_input)
#
# RCM = ReferenceCustomer()
# RCM.train(processed_input)
# user_ids = [50]
# user_features = [{'city': None, 'color': 2}]
# recommended_products = [['a']]
# single_prediction_input = PredictionInput()
# single_prediction_input.set_user_id(user_ids)
# single_prediction_input.set_user_features(user_features)
# single_prediction_input.set_recommended_products(recommended_products)
#
# result = RCM.predict(single_prediction_input)
# print(result)

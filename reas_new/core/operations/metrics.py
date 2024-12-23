import numpy as np

from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature


class Metrics:

    def __init__(self):
        pass

    def precision_at_k(self, actual, predicted, k=2):
        """
        Calculate precision at K for a list of actual and predicted values.

        Parameters:
        - actual (list): The list of actual items.
        - predicted (list): The list of predicted items.
        - k (int): The value of K for precision calculation.

        Returns:
        - float: Precision at K.
        """

        if not isinstance(actual, list) or not isinstance(predicted, list):
            raise ValueError("Both 'actual' and 'predicted' must be lists.")

        if not actual or not predicted:
            raise ValueError("Both 'actual' and 'predicted' lists must not be empty.")

        if k < 1:
            raise ValueError("K must be greater than or equal to 1.")

        if k > len(predicted):
            raise ValueError("K is greater than the length of predicted results.")

        # Calculate precision at K
        intersection = np.intersect1d(actual, predicted[:k])
        precision = len(intersection) / k

        return precision

    def recall_at_k(self, actual, predicted, k=2):
        """
        Calculate recall at K for a list of actual and predicted values.

        Parameters:
        - actual (list): The list of actual values.
        - predicted (list): The list of predicted values.
        - k (int): The value of K for recall calculation.

        Returns:
        - float: Recall at K.
        """
        # Validate input
        if not isinstance(actual, list) or not isinstance(predicted, list):
            raise ValueError("Both 'actual' and 'predicted' must be lists.")

        if not actual or not predicted:
            raise ValueError("Both 'actual' and 'predicted' lists must not be empty.")

        if k < 1:
            raise ValueError("K must be greater than or equal to 1.")

        if k > len(predicted):
            raise ValueError("K is greater than the length of predicted results.")

        # Calculate recall at K
        intersection = np.intersect1d(actual, predicted[:k])
        recall = len(intersection) / len(actual) if len(actual) > 0 else 0.0

        return recall

    def dcg_at_k(self, relevance, k):
        """
        Calculate Discounted Cumulative Gain (DCG) at a specified depth (k).

        Parameters:
        - relevances (List[float]): List of relevance scores.
        - k (int): Depth at which to calculate DCG.

        Returns:
        - float: DCG at the specified depth.
        """
        try:
            relevance = np.asfarray(relevance)[:k]
            discounts = np.log2(np.arange(len(relevance)) + 2)
            return np.sum(relevance / discounts)
        except Exception as e:
            raise ValueError(f"Error calculating DCG: {e}")

    def ndcg_at_k(self, actual, predicted, k=2):
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG) at a specified depth (k).

        Parameters:
        - actual (List): List of actual relevant items.
        - predicted (List): List of predicted items.
        - k (int): Depth at which to calculate NDCG.

        Returns:
        - float: NDCG at the specified depth.
        """
        try:
            actual_relevance = [1 if item in actual else 0 for item in predicted]
            dcg = self.dcg_at_k(actual_relevance, k)
            ideal_relevance = [1] * len(actual)
            ideal_dcg = self.dcg_at_k(ideal_relevance, k)
            return dcg / ideal_dcg if ideal_dcg > 0 else 0
        except Exception as e:
            raise ValueError(f"Error calculating NDCG: {e}")

    def calculate_coverage(self, predicted_df, length_of_products):
        """
        Calculate coverage based on the number of unique predicted products.

        Parameters:
        - predicted_df (pd.DataFrame): DataFrame containing the column 'Predicted_Products' with lists of predicted products.
        - length_of_products (int): Total number of unique products in the dataset.

        Returns:
        - float: Coverage as a fraction of unique predicted products to the total number of unique products.
        """
        try:
            # Explode the predicted products, calculate unique product count, and coverage
            unique_product_count = predicted_df[
                constants.REAS_PREDICTED_PRODUCT_ID_COLUMN].explode().nunique()
            coverage = unique_product_count / length_of_products
            return coverage
        except Exception as e:
            raise ValueError(f"Error calculating coverage: {e}")

    def calculate_accuracy(self, tested_df):
        """
        Calculate accuracy based on matching actual and predicted products.

        Parameters:
        - tested_df (pd.DataFrame): DataFrame containing columns 'Actual_Product' and 'Predicted_Products'.

        Returns:
        - float: Overall accuracy as the fraction of correctly predicted products.
        """
        try:
            # Create a 'Match' column based on the comparison of actual and predicted products
            tested_df['Match'] = tested_df.apply(
                lambda row: 1 if row[constants.REAS_PRODUCT_ID_COLUMN][0] in row[
                    constants.REAS_PREDICTED_PRODUCT_ID_COLUMN] else 0,
                axis=1)

            # Sum up the 'Match' column to get the count of correct predictions
            correct_predictions = tested_df[constants.MATCH].sum()

            # Calculate overall accuracy
            overall_accuracy = correct_predictions / len(tested_df)
            return overall_accuracy
        except Exception as e:
            raise ValueError(f"Error calculating accuracy: {e}")



    # Main Model Ranker Method


# a = {
#         constants.RECOMMENDATION_TYPE: "FREQUENT_BUY",
#         "models": [
#             {
#                 "model": "cpt",
#                 "score_info": {
#                     "precision": 0.8,
#                     "recall": 0.7,
#                     "coverage": 0.5,
#                     "ndcg": 0.6
#                 },
#                 "stats": {
#                     "time_taken_for_training": 10,
#                     "time_taken_for_prediction": 4,
#                     "peak_memory ": 20
#                 },
#                 "model_object":"<tyuii>"
#             },
#             {
#                 "model": "lightfm",
#                 "score_info": {
#                     "precision": 0.8,
#                     "recall": 0.7,
#                     "coverage": 0.5,
#                     "ndcg": 0.6
#                 },
#                 "stats": {
#                     "time_taken_for_training": 10,
#                     "time_taken_for_prediction": 3.5,
#                     "peak_memory ": 20
#                 },
#                 "model_object":"<ty678uii>"
#             }
#         ]
# }

# w = {'type': "FREQUENT_BUY", 'models': [{'model': 'TRANSACTION_CO_MATRIX', 'score_info': {'precision': 0.0, 'recall': 0.0, 'coverage': 0.02, 'ndcg': 0.0}, 'stats': {'time_taken_for_training': 0.1359, 'time_taken_for_prediction': 0.0005, 'peak_memory': 425.429}, 'model_object': None}], 'message': []}
# d = Evaluator()
# print(d.get_best_model(w))
# print(Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.value)

# b ={
#         constants.RECOMMENDATION_TYPE: "first_buy",
#         "models": [
#             {
#                 "model": "Popular",
#                 "score_info": {
#                     "accuracy": 0.8,
#                     "ndcg": 0.7,
#                     "coverage": 0.5
#                 },
#                 "stats": {
#                     "time_taken_for_training": 10,
#                     "time_taken_for_prediction": 4,
#                     "peak_memory ": 20
#                 }
#             },
#             {
#                 "model": "HNSW",
#                 "score_info": {
#                     "accuracy": 0.9,
#                     "ndcg": 0.7,
#                     "coverage": 0.5
#                 },
#                 "stats": {
#                     "time_taken_for_training": 10,
#                     "time_taken_for_prediction": 4,
#                     "peak_memory ": 20
#                 }
#             }
#         ]
# }

# print(d.get_best_model(b))

# # Example usage
# # Example data for 7 user IDs with actual and predicted products
# user_ids = [101, 102, 103, 104, 105, 106, 107]
# actual_products = [1, 2, 3, 3, 5, 6, 7]  # Single product for each user
# predicted_products = [[1, 2, 4], [2, 5, 7], [3, 6], [1, 4], [2, 3, 5], [1, 3, 5], [1, 2, 4]]

# # Randomly select a single product from the predicted products for each user
# actual_products = [random.choice(predicted) for predicted in predicted_products]

# # Create a DataFrame
# df1 = pd.DataFrame({
#     'userID': user_ids,
#     'Actual_Product': actual_products,
#     'Predicted_Products': predicted_products
# })

# # Display the DataFrame
# print(df1)

# import pandas as pd
# import random

# # Example data for 7 user IDs with actual and predicted product lists
# user_ids = [101, 102, 103, 104, 105, 106, 107]
# actual_products = [[1, 2, 3], [2, 4, 6], [3, 5], [1, 4, 5], [2, 3], [1, 3, 4, 5], [1, 2]]
# predicted_products = [[1, 2, 4], [2, 5, 7], [3, 6,1], [1, 4,2], [2, 3, 5], [1, 3, 5], [1, 2, 4]]

# # Create a list of dictionaries containing user IDs, actual, and predicted product lists
# data = []
# for i in range(len(user_ids)):
#     data.append({
#         'UserID': user_ids[i],
#         'Actual_Products': actual_products[i],
#         'Predicted_Products': predicted_products[i]
#     })

# # Create a DataFrame from the list of dictionaries
# df = pd.DataFrame(data)

# # Display the DataFrame
# print(df)

# d = ReasEvaluation()
# print(d.get_evaluation_score("CWBAB","CPT+",df,8))



# """
#  @Author  Deeps (11678)
#  @email   deepan.mn@zohocorp.com
#  @Date   16/10/23
#
# """
#
# from typing import List, Hashable, Any
# from cpt.cpt import Cpt
# from src.PurchaseAnalytics.reas_new.core.algorithm.model import DataModel
# from src.PurchaseAnalytics.reas_new.core.utils import constants
#
#
# class CPTPlus(DataModel):
#
#
#     def __init__(self):
#         super().__init__()
#         self.model = None
#
#     def train(self, list_of_sequences: List[List[Hashable]]) -> None:
#
#         """
#         Train the recommendation model on a list of sequences.
#
#         Parameters:
#             list_of_sequences (List[List[Hashable]]): A list of sequences for training the model.
#             hyperparameters (dict, optional): Hyperparameters to configure the recommendation model.
#
#         Returns:
#             None
#         """
#
#         self.model = Cpt(split_length=constants.CPT_PLUS_TUNED_PARAM_SPLIT_LENGTH,noise_ratio=constants.CPT_PLUS_TUNED_PARAM_NOISE_RATIO, MBR=constants.CPT_PLUS_TUNED_PARAM_MBR)
#         self.model.fit(list_of_sequences)
#
#     def retrain(self, list_of_sequences: List[List[Hashable]]) -> None:
#         """
#         Retrain the recommendation model on a new list of sequences.
#
#         Parameters:
#             list_of_sequences (List[List[Hashable]]): A list of sequences for retraining the model.
#             hyperparameters (dict, optional): Hyperparameters to configure the recommendation model.
#
#         Returns:
#             None
#         """
#
#         self.train(list_of_sequences)
#
#     def predict(self, list_of_prediction_sequences: List[Hashable], num_recommendations: int = constants.CPT_RECOMMENDATION_COUNT, bulk_prediction=False) :
#         """
#         Generate recommendations for a list of input sequences.
#
#         Parameters:
#             list_of_prediction_sequences (List[Hashable]): A list of input sequences.
#             num_recommendations (int, optional): The number of recommendations to generate for each input sequence. Defaults to 1.
#
#         Returns:
#             List[List[Any]]: A list of recommendation sequences.
#         """
#         if self.model is None:
#             raise ValueError("Model has not been trained. Please call 'train' or 'retrain' first.")
#         if not bulk_prediction:
#             if self.__is_list_of_lists(list_of_prediction_sequences):
#                 raise ValueError(
#                     "More than one sequence found in 'list_of_prediction_sequences' param, set 'bulk_prediction = True' to process multiple prediction_sequences.")
#             else:
#                 list_of_prediction_sequences = self.__convert_to_list_of_lists(list_of_prediction_sequences)
#                 recommendations = self.model.predict_k(list_of_prediction_sequences, num_recommendations)
#                 recommendation_results = self.__convert_to_single_list(recommendations)
#                 return recommendation_results
#         else:
#             print("bulk")
#             recommendations = self.model.predict_k(list_of_prediction_sequences, num_recommendations)
#             recommendation_results = self.__convert_to_single_list(recommendations)
#             return recommendation_results
#
#     def __convert_to_single_list(self, input_list):
#         result = []
#         for item in input_list:
#             if isinstance(item, list):
#                 result.extend(item)
#             else:
#                 result.append(item)
#         return result
#     def __convert_to_list_of_lists(self, input_list):
#         return [input_list]
#
#     def __is_list_of_lists(self, input_list):
#         return isinstance(input_list, list) and all(isinstance(sub_list, list) for sub_list in input_list)
#
#
#
#
#
#

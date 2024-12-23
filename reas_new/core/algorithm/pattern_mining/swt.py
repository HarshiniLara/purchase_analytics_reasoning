"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/10/23

"""

from typing import List, Hashable
from subseq.subseq import Subseq
import logging
from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants

from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput

"Succinct BWT-Based Sequence Prediction(Subseq)"


class SWT(Abstract):

    def __init__(self,):
        self.model = None
        super().__init__()
        self.pre_processed_data = None

    def pre_process(self, processed_input: InputProcessor, splitted_input: SplittedInput):
        transaction_data = splitted_input.next_buy.train_split.transaction_data
        transaction_data = transaction_data.sort_values(by=constants.REAS_TRANSACTION_DATE_COLUMN,
                                                        ascending=False).groupby(
            constants.REAS_USER_ID_COLUMN).agg(
            {constants.REAS_PRODUCT_ID_COLUMN: list}).reset_index()
        list_of_seq = list(transaction_data['reas_product_id'])
        self.pre_processed_data = list_of_seq
        return self

    def train(self, processed_input: InputProcessor, splitted_input: SplittedInput):
        """
        Train the SWT data model on a list of sequences.

        Args:
            list_of_sequences (List[List[Hashable]]): A list of sequences, where each sequence is a list of hashable items.

        Returns:
            None
        """

        self.model = Subseq(constants.SUBSEQ_THRESHOLD_PARAM)
        self.model.fit(self.pre_processed_data)
        return self

    def retrain(self,processed_input: InputProcessor, splitted_input: SplittedInput) -> None:
        """
        ReTrain the SWT data model on a list of sequences.

        Args:
            list_of_sequences (List[List[Hashable]]): A list of sequences, where each sequence is a list of hashable items.

        Returns:
            None
        """
        self.train()

    def predict(
            self,
            prediction_input: PredictionInput,
            num_recommendation: int = constants.NUM_RECOMMENDATION
    ) -> list:
        """
        Generate recommendations using the trained model for a list of prediction sequences.

        Args:
            reas_prediction_input (ReasPredictionInput): Reas Prediction Input object.
            num_recommendations (int, optional): The number of recommendations to generate for each sequence. Default is 3.
            bulk_prediction : Whether to process bulk users

        Returns:
            List: A list of recommendations for each input sequence, where each recommendation is represented as a data structure.
        """

        prediction_sequences = prediction_input.get_purchase_sequence()
        recommendation_result = self.__run_bulk_prediction(prediction_sequences)
        return recommendation_result

    def __run_bulk_prediction(self, list_of_list):
        bulk_prediction_list = []
        for i in list_of_list:
            recommendation = self.model.predict_k(i, constants.SUBSEQ_RECOMMENDATION_COUNT)
            bulk_prediction_list.append(recommendation)
        return bulk_prediction_list

    def __is_list_of_lists(self, input_list):
        return isinstance(input_list, list) and all(isinstance(sub_list, list) for sub_list in input_list)

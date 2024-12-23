import logging

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.algorithm.factorisation_machine.light_fm import light_fm_constants
from src.PurchaseAnalytics.reas_new.core.algorithm.factorisation_machine.light_fm.light_fm import LightFM
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput


class ColdStartLightFM(Abstract):
    """
    uses light FM algorithm to recommend first buy products for cold start user
    """
    def __init__(self):
        super().__init__()
        self.column_info = self.get_column_info()
        self.model = None
        self.pre_processed_user_data = None
        self.pre_processed_item_data = None
        self.pre_processed_transaction_data = None

    def pre_process(self, splitted_input: SplittedInput,
                    processed_input: InputProcessor):
        """
        Pre-process the input data for training.

        Parameters:
        - splitted_input: SplittedInput, contains the train and test splits of the data.
        - processed_input: InputProcessor, processes the input data.

        Returns:
        - self: ColdStartLightFM, the instance with pre-processed data.
        """
        self.pre_processed_user_data = splitted_input.first_buy.train_split.user_data
        self.pre_processed_transaction_data = splitted_input.first_buy.train_split.transaction_data
        self.pre_processed_transaction_data[
            constants.LABEL_COLUMN] = constants.LABEL_VALUE
        self.pre_processed_item_data = splitted_input.first_buy.train_split.product_data
        return self

    def train(
            self,
            splitted_input: SplittedInput,
            processed_input: InputProcessor
    ):
        """
        Train the LightFM model.

        Parameters:
        - splitted_input: SplittedInput, contains the train and test splits of the data.
        - processed_input: InputProcessor, processes the input data.

        Returns:
        - self: ColdStartLightFM, the instance with the trained model.
        """
        try:
            self.model = LightFM()
            self.model.train(self.pre_processed_user_data, self.pre_processed_item_data,
                             self.pre_processed_transaction_data)
            return self
        except Exception as e:
            logging.exception(f"Exception while training FirstBuyLightFMModel Exception :: {e}")
            return None

    def retrain(self, reas_training_input: Input):
        """
        Retrain the existing LightFM model with new data.

        Parameters:
        - reas_training_input: Input, contains the new training data.

        Returns:
        - model: LightFM, the retrained model.
        """
        try:
            user_data = reas_training_input.get_user().get_dataset()
            transactions = reas_training_input.get_transaction().get_transaction_data().get_dataset()
            transactions[constants.LABEL_COLUMN] = constants.LABEL_VALUE
            product_data = reas_training_input.get_product().get_dataset()

            self.model = self.model.retrain(user_data, product_data, transactions, self.column_info,
                                            base_process=False)
            return self.model
        except Exception as e:
            logging.exception(f"Exception while re-training FirstBuyLightFMModel Exception :: {e}")
            return None

    def predict(
            self,
            prediction_input: PredictionInput,
            bulk=False
    ):
        """
        Predict recommended products for a user.

        Parameters:
        - prediction_input: PredictionInput, contains the user ID and user features for prediction.
        - bulk: bool, whether to perform bulk prediction (default is False).

        Returns:
        - list: A list of recommended products.
        """
        try:
            user_id = prediction_input.user_ids
            user_features = prediction_input.user_features
            return self.model.predict(
                user_id,
                existing=False,
                user_features=user_features
            )
        except Exception as e:
            logging.exception(f"FirstBuyLightFMModel :: Exception while prediction  - {e} ")
            return []

    def get_column_info(self):
        """
        Return the required column information for training and retraining the LightFM model.

        Returns:
        - dict: A dictionary containing column mappings for transactions, users, and products.
        """
        return {
            light_fm_constants.TRANSACTION_KEY: {
                light_fm_constants.TIMESTAMP_COLUMN_KEY: constants.REAS_TRANSACTION_DATE_COLUMN,
                light_fm_constants.PRODUCT_COLUMN_KEY: constants.REAS_PRODUCT_ID_COLUMN,
                light_fm_constants.USER_COLUMN_KEY: constants.REAS_USER_ID_COLUMN,
                light_fm_constants.LABEL_COLUMN_KEY: constants.LABEL_COLUMN
            },
            light_fm_constants.USER_KEY: {
                light_fm_constants.UNIQUE_COLUMN_KEY: constants.REAS_USER_ID_COLUMN
            },
            light_fm_constants.PRODUCT_KEY: {
                light_fm_constants.UNIQUE_COLUMN_KEY: constants.REAS_PRODUCT_ID_COLUMN
            }
        }

"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import logging
import pickle
import sys
import time

from src.PurchaseAnalytics.reas_new.core.config.recommender import Recommender
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.output import Output
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
import json


class Engine:
    def __init__(self, reas_id: str, zg_id: str = ""):
        self.reas_id = reas_id
        self.zg_id = zg_id

    def train(self, input_data: Input(), to_be_trained: list = [member for member in Recommender]):
        logging.info(f"Training started for org - {self.zg_id} having configuration {self.reas_id}")
        training_output = Output()
        try:
            multi_model_info = {
                constants.MULTI_MODEL_INFO: []
            }
            self.validate_to_be_trained(to_be_trained)
            processed_input = InputProcessor(input_data).rename_reas_input_cols()
            dataset_info = processed_input.get_dataset_info(processed_input)
            logging.info(f"\n\nprocessed user data - {processed_input.get_user().get_dataset().shape}\ncolumns - {processed_input.get_user().get_dataset().columns}\nprocessed transaction data - {processed_input.get_transaction().get_transaction_data().get_dataset().shape}\ncolumns - {processed_input.get_transaction().get_transaction_data().get_dataset().columns}\nprocessed product data - {processed_input.get_product().get_dataset().shape}\ncolumns - {processed_input.get_product().get_dataset().columns}")
            logging.info(f"\n\nuser data - {processed_input.get_user().get_dataset().to_string()}\ntransaction input - {processed_input.get_transaction().get_transaction_data().get_dataset().to_string()}\nproduct input - {processed_input.get_product().get_dataset().to_string()}")
            training_start_time = time.time()
            for recommender_type in to_be_trained:
                current_category_start_time = time.time()
                recommender_class = recommender_type.value
                recommender_object = recommender_class(processed_input)
                model_eval_stats, model_training_output = recommender_object.train()
                if model_eval_stats:
                    model_eval_stats[constants.CATEGORY_RUN_TIME] = time.time() - current_category_start_time
                try:
                    # model_size = get_obj_size(model_training_output, unit=SIZE_UNIT.KB)
                    model_size = sys.getsizeof(pickle.dumps(model_training_output))/1024
                    logging.info(f"Reas : Trained model size for {recommender_type.name} is {model_size} KB for zg_id - {self.zg_id} and reas_id {self.reas_id}")
                    model_eval_stats[constants.MODEL_OBJECT_SIZE] = model_size
                except Exception as e:
                    logging.info(f"Exception while calculating model size - {e}")

                multi_model_info[constants.MULTI_MODEL_INFO].append(model_eval_stats)
                training_output.set_model_names(recommender_type.name, model_training_output)
            multi_model_info[constants.DATASET_INFO] = dataset_info
            multi_model_info[constants.REAS_ID] = self.reas_id
            multi_model_info[constants.ZG_ID] = self.zg_id
            training_end_time = time.time()

            # Multi model logs
            training_output.set_multi_model_info(multi_model_info)
            training_output.set_multi_model_run_time(round(training_end_time - training_start_time, 4))

            if training_output is not None:
                logging.info(f"reas training output status for org - {self.zg_id} having configuration {self.reas_id} is - {training_output.status}")
                logging.info(
                    f"reas training output multi_model_info- {training_output.multi_model_info}")
                logging.info(f"Training started for org - {self.zg_id} having configuration {self.reas_id}")
                logging.info(f"Total Multi model run time for org {self.zg_id} and its configuration {self.reas_id} is - {training_output.multi_model_run_time}")
                for key, val in training_output.model_names.items():
                    logging.info(f"org_id - {self.zg_id}\nconfig_id -{self.reas_id}\nstatus - {val.status}\ncategory - {val.category}\nBest model_name - {val.model_name}\nBest model_object - {val.model_object}\n")
            else:
                logging.info(f"reas multi model info for org_id - {self.zg_id}\nconfig_id -{self.reas_id} - {multi_model_info}\n")
            # Multi model logs completed
            return training_output
        except Exception as e:
            logging.exception(f"Reas Engine train : Exception for zg_id {self.zg_id} & config id {self.reas_id} - {e}")
            return training_output

    def predict(self, training_output: Output,
                prediction_input: PredictionInput, to_be_predicted: list = [member for member in Recommender]):
        prediction_output = {
            constants.PREDICTIONS: {}
        }
        for recommender_type in to_be_predicted:
            try:
                start = time.time()
                logging.info(f"type - {recommender_type}\n\n")
                logging.info(f"user_id - {prediction_input.get_user_id()}\n\n")
                logging.info(f"last_buy_id - {prediction_input.get_last_buy_id()}\n\n")
                logging.info(f"purchase_sequence - {prediction_input.get_purchase_sequence()}\n\n")
                logging.info(f"recommended_products - {prediction_input.get_recommended_products()}\n\n")
                logging.info(
                    f"last_bought_products_with_weights - {prediction_input.get_last_bought_products_with_weights()}\n\n")
                trained_model = recommender_type.value()
                prediction_output[constants.PREDICTIONS][recommender_type.name] = trained_model.predict(training_output,
                                                                                                        prediction_input)
                user_ids = prediction_input.get_user_id()
                if user_ids:
                    logging.info(f"REAS: Prediction for {recommender_type} for {len(user_ids)} users - {time.time() - start} Seconds")
                else:
                    logging.info(f"REAS: Prediction for {recommender_type} :- {time.time() - start} Seconds")
            except Exception as e:
                logging.exception(f"Exception while {recommender_type.name} prediction  : {e}")
        return prediction_output

    def validate_to_be_trained(self, to_be_trained: list):
        for element in to_be_trained:
            if not isinstance(element, Recommender):
                raise TypeError(f"Expected a list of Recommender objects, but got {type(element)}")


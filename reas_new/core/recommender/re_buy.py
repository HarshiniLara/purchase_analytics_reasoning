"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import logging
import time
import tracemalloc

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.recurrence_finder import RecurrenceFinder
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import RecommenderModel, _RE_BUY_MODELS
from src.PurchaseAnalytics.reas_new.core.operations.metrics import Metrics
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput

logger = ReasLogger("RecurrenceFinder")


class RecurrenceFinder(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in RecommenderModel.RE_BUY.value]):
        """
        Initializes the RecurrenceFinder class with the given parameters.

        Args:
        - processed_input (InputProcessor, optional): The processed input data.
        - models_to_run (list, optional): List of models to run. Defaults to all models in RecommenderModel.RE_BUY.value.
        """
        self.evaluation_metrics = {
            "type": Recommendation_Feature.RE_BUY.name,
            "models": [],
            "message": []
        }
        self.processed_input = processed_input
        self.splitted_input: SplittedInput = None
        self.evaluator: Metrics = Metrics()
        self.models_to_run = models_to_run
        self.training_output: ModelInfo = None
        self.transaction_data = None
        self.product_data = None
        self.userdata = None
        self.best_model_info = None


        super().__init__()

    def pre_process(self):
        """
        Pre-processes the input data and checks if the splitted input is available.
        If not, it sets an error message in the evaluation metrics.
        """
        if self.splitted_input is not None:
            self.evaluation_metrics['message'] = [
                {
                    "model": model.name,
                    "error_msg": "No dataset found in REAS RB buy split"
                }
                for model in _RE_BUY_MODELS]
            self.training_output = construct_training_output(category=Recommendation_Feature.RE_BUY.name)
            return self.evaluation_metrics, self.training_output

    def train(self):
        """
        Trains the models specified in models_to_run on the pre-processed data.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """
        self.pre_process()
        for model in _RE_BUY_MODELS:
            if model.name in self.models_to_run:
                try:
                    logger.info(f'{model.name} training started')
                    model_evals = self.execute(model=model.value(),
                                               category=Recommendation_Feature.RE_BUY.name,
                                               model_name=model.name, evaluator=self.evaluator,
                                               splitted_input=self.splitted_input,
                                               processed_input=self.processed_input)
                    if isinstance(model_evals, str):
                        raise Exception(model_evals)
                    self.evaluation_metrics['models'].append(model_evals)
                    logger.info(f'{model.name} successfully trained')
                except Exception as e:
                    logger.exception(f'{model.name} encountered an error during training process.\n{e}')
                    self.evaluation_metrics['message'].append({
                        "model": model.name,
                        "error_msg": str(e)
                    })

        if len(self.evaluation_metrics['models']) < 1:
            self.best_model_info = {
                'model_name': Recommendation_Feature.RE_BUY.value,
                'model_object': None,
                'stats': None,
                'score_info': None
            }
            self.training_output = construct_training_output(category=Recommendation_Feature.RE_BUY.name,
                                                             best_model_info=self.best_model_info
                                                             )
            for model in self.evaluation_metrics[constants.MODELS]:
                model.pop(constants.MODEL_OBJECT)
            return self.evaluation_metrics, self.training_output

        try:
            self.best_model_info = {
                'model_name': Recommendation_Feature.RE_BUY.value,
                'model_object': self.evaluation_metrics.get('models')[0].get('model_object'),
                'stats': self.evaluation_metrics.get('models')[0].get('stats'),
                'score_info': self.evaluation_metrics.get('models')[0].get('score_info')
            }
            self.training_output = construct_training_output(category=Recommendation_Feature.RE_BUY.name,
                                                             best_model_info=self.best_model_info
                                                             )
            self.training_output.status = constants.Status.SUCCESS.value
        except Exception as e:
            logger.exception(f'Problem occurred while ranking the models:\n{e}')
            self.training_output = construct_training_output(category=Recommendation_Feature.RE_BUY.name)

        for model in self.evaluation_metrics['models']:
            model.pop('model_object')

        return self.evaluation_metrics, self.training_output

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        """
        Generates predictions for the Recurrence Finder recommendation feature.

        Args:
        - training_output (Output): The output from the training phase, containing the trained model information.
        - prediction_input (PredictionInput): The input data for generating predictions.

        Returns:
        - dict: A dictionary containing the prediction output.
        """
        prediction_results = {"status": "success"}
        result = predictor(
            training_output.model_names[Recommendation_Feature.RE_BUY.name].model_object,
            prediction_input=prediction_input
        )
        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results

    def retrain(self, *args):
        pass

    @timeout(duration=constants.TIMEOUT, default_response='Model training exceeded time limit')
    def execute(self,
                model,
                category,
                model_name,
                evaluator,
                **model_kwargs,
                ):
        """
        Executes the training process for a given model.

        Args:
        - model: The model to train.
        - category: The category of the model.
        - model_name: The name of the model.
        - evaluator: The evaluator to use.
        - **model_kwargs: Additional keyword arguments for the model.

        Returns:
        - dict: A dictionary containing model training statistics and the trained model object.
        """
        try:
            # Start tracking memory and training time
            tracemalloc.start()
            training_start_time = time.time()
            processed_input = model_kwargs.get(constants.PROCESSED_INPUT)
            # Train the model
            recurrence_finder_model = model.train(processed_input=processed_input)

            # Get peak memory usage, stop tracking memory and time
            training_end_time = time.time()
            peak_memory = get_memory_usage()
            tracemalloc.stop()

            # Create prediction inputs
            user_list = self.__create_prediction_inputs(reas_ml_input=processed_input)

            # Start tracking prediction time
            pred_start_time = time.time()

            # Run predictions
            _ = model.predict(prediction_input=user_list)

            # Stop tracking prediction time
            pred_end_time = time.time()

            # Get evaluation scores
            recurrence_finder_model_info = self.__get_evaluation_metrics(recurrence_finder_model=recurrence_finder_model,
                                                                         train_time=round(training_end_time - training_start_time,
                                                                             4),
                                                                         pred_time=round(pred_end_time - pred_start_time, 4),
                                                                         peak_memory=peak_memory)

            recurrence_finder_model_info[constants.MODEL_OBJECT] = recurrence_finder_model

            return recurrence_finder_model_info
        except Exception as e:
            logging.exception(f"RE_BUY : error occurred while training Exception:\n{e}')")
            return f"Error occurred during predictions: {e}"

    def __create_prediction_inputs(self, reas_ml_input: InputProcessor):
        """
        Creates prediction inputs from the processed input data.

        Args:
        - reas_ml_input (InputProcessor): The processed input data.

        Returns:
        - list: List of user IDs for prediction.
        """
        user_ids = reas_ml_input.get_transaction().get_transaction_data().get_dataset()[
            constants.REAS_USER_ID_COLUMN]
        return list(user_ids)

    def __get_evaluation_metrics(self,
                                 recurrence_finder_model: RecurrenceFinder,
                                 train_time: float,
                                 pred_time: float,
                                 peak_memory: float
                                 ):
        """
        Retrieves evaluation metrics for the trained model.

        Args:
        - recurrence_finder_model (RecurrenceFinder): The trained model.
        - train_time (float): Training time.
        - pred_time (float): Prediction time.
        - peak_memory (float): Peak memory usage during training.

        Returns:
        - dict: A dictionary containing model evaluation metrics.
        """
        model_evaluation_metrics = {'model': 'recurrence_finder'}

        model_evaluation_metrics['score_info'] = recurrence_finder_model.get_evaluation_metrics()
        model_evaluation_metrics['stats'] = {
            'time_taken_for_training': train_time,
            'time_taken_for_prediction': pred_time,
            'peak_memory': peak_memory
        }

        return model_evaluation_metrics

    def get_best_model(self, *args):
        pass

    def split(self, *args):
        pass

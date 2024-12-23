"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import numpy as np
import json
import time
import tracemalloc

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import _NEXT_PURCHASE_DATE_MODELS
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output, PerformanceMetrics
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput

logger = ReasLogger("NextPurchaseDate")


# @timeout(duration=constants.TIMEOUT, default_response='Model training exceeded time limit')
class NextPurchaseDate(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in _NEXT_PURCHASE_DATE_MODELS]):
        """
        Initializes the NextPurchaseDate class with the given parameters.

        Args:
        - processed_input (InputProcessor, optional): The processed input data.
        - models_to_run (list, optional): List of models to run. Defaults to all models in _NEXT_PURCHASE_DATE_MODELS.
        """
        self.evaluation_metrics = {
            "type": Recommendation_Feature.NEXT_PURCHASE_DATE.name,
            "models": [],
            "message": []
        }
        self.processed_input = processed_input
        self.models_to_run = models_to_run
        self.training_output: ModelInfo = None
        self.transaction_data = None
        self.product_data = None
        self.userdata = None
        self.best_model_info = None

        super().__init__()

    def pre_process(self):
        """
        Pre-processes the input data. This method is currently a placeholder.
        """
        pass

    def default_serializer(self, obj):
        """
        Serializes various types of objects to a JSON-compatible format.

        Args:
        - obj: The object to serialize.

        Returns:
        - The serialized object.
        """
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return str(obj)

    def train(self):
        """
        Trains the models specified in models_to_run on the pre-processed data.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """
        self.pre_process()
        for model in _NEXT_PURCHASE_DATE_MODELS:
            if model.name in self.models_to_run:
                logger.info('NEXT purchase date model training started')
                try:
                    next_purchase_date_evals = self.execute(model=model.value(), category=None,
                                                            model_name=None, evaluator=None,
                                                            processed_input=self.processed_input)
                    if isinstance(next_purchase_date_evals['model_object'], str):
                        raise Exception(next_purchase_date_evals["model_object"])
                    self.evaluation_metrics['models'].append(next_purchase_date_evals)
                    logger.info('NEXT purchase date model successfully trained')
                except Exception as e:
                    logger.exception(
                        f'NEXT purchase date model encountered and error during training prcoess.\n{e}')
                    self.evaluation_metrics['message'].append({
                        "model": model.name,
                        "error_msg": str(e)
                    })

        if len(self.evaluation_metrics['models']) < 1:
            self.training_output = ModelInfo(category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
                                             model_name=self.best_model_info,
                                             model_object=None,
                                             performance_metrics=PerformanceMetrics(
                                                 evaluation_metrics=self.best_model_info,
                                                 stats=self.best_model_info
                                             ))
            return self.evaluation_metrics, self.training_output
        best_model_info = {
            'model_name': Recommendation_Feature.NEXT_PURCHASE_DATE.name,
            'model_object': self.evaluation_metrics['models'][0]['model_object'],
            'stats': self.evaluation_metrics['models'][0]['stats']
        }

        self.training_output = construct_training_output(category=Recommendation_Feature.NEXT_PURCHASE_DATE.name,
                                                         best_model_info=best_model_info
                                                         )
        self.training_output.status = constants.Status.SUCCESS.value
        for model in self.evaluation_metrics['models']:
            model.pop('model_object')
        return self.evaluation_metrics, self.training_output

    def split(self):
        """
        Splits the data into training and testing sets. This method is currently a placeholder.
        """
        pass

    @timeout(duration=constants.TIMEOUT, default_response='Model training exceeded time limit')
    def execute(
            self,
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
        - category: The category of the model (unused).
        - model_name: The name of the model (unused).
        - evaluator: The evaluator to use (unused).
        - **model_kwargs: Additional keyword arguments for the model.

        Returns:
        - dict: A dictionary containing model training statistics and the trained model object.
        """
        # Start tracking memory and training time
        tracemalloc.start()
        training_start_time = time.time()
        processed_input = model_kwargs.get('processed_input')
        # Train the model
        next_purchase_date_model_results = model.train(processed_input=processed_input)

        # Get peak memory usage, stop tracking memory and time
        training_end_time = time.time()
        peak_memory = get_memory_usage()
        tracemalloc.stop()

        return {
            "model": "NEXT_PURCHASE_DATE",
            "stats": {
                "time_taken_for_training": round(training_end_time - training_start_time, 4),
                "peak_memory": peak_memory
            },
            "model_object": next_purchase_date_model_results
        }

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        """
        Generates predictions for the Next Purchase Date recommendation feature.

        Args:
        - training_output (Output): The output from the training phase, containing the trained model information.
        - prediction_input (PredictionInput): The input data for generating predictions.

        Returns:
        - dict: A dictionary containing the prediction output.
        """
        prediction_results = {"status": "success"}
        prediction_output = []
        model_object = training_output.model_names[Recommendation_Feature.NEXT_PURCHASE_DATE.name].model_object
        if model_object is not None:
            prediction_output = model_object.predict(prediction_input=prediction_input)
        prediction_results['results'] = [item for item in prediction_output if 'next_purchase_date' in item.keys() and item['next_purchase_date'] is not None]
        if len(prediction_output) == 0:
            prediction_results['status'] = 'failure'
        return prediction_results

    def retrain(self, *args):
        """
        Retrains the models with the given arguments. This method is currently a placeholder.

        Args:
        - *args: Variable length argument list.
        """
        pass

    def get_best_model(self, *args):
        """
        Identifies the best model based on evaluation metrics. This method is currently a placeholder.

        Args:
        - *args: Variable length argument list.
        """
        pass

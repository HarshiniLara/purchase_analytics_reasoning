"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import time
import tracemalloc

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import _REFERENCE_CUSTOMER_MODELS
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput

logger = ReasLogger("ReferenceCustomer")


class ReferenceCustomer(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in _REFERENCE_CUSTOMER_MODELS]):
        """
        Initializes the ReferenceCustomer class with the given parameters.

        Args:
        - processed_input (InputProcessor, optional): The processed input data.
        - models_to_run (list, optional): List of models to run. Defaults to all models in _REFERENCE_CUSTOMER_MODELS.
        """
        self.evaluation_metrics = {
            "type": Recommendation_Feature.REFERENCE_CUSTOMER.name,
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
        pass

    def train(self):
        """
        Trains the models specified in models_to_run on the pre-processed data.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """
        self.pre_process()
        for model in _REFERENCE_CUSTOMER_MODELS:
            if model.name in self.models_to_run:
                logger.info('Reference customer model training started')
                try:
                    reference_customer_evals = self.execute(model=model.value(), category=None,
                                                            model_name=None, evaluator=None,
                                                            processed_input=self.processed_input)
                    if isinstance(reference_customer_evals, str):
                        raise Exception(reference_customer_evals)
                    self.evaluation_metrics['models'].append(reference_customer_evals)
                    logger.info('Reference customer model successfully trained')
                except Exception as e:
                    logger.exception(
                        f'Reference customer model encountered and error during training prcoess.\n{e}')
                    self.evaluation_metrics['message'].append(
                        {
                            "model": model,
                            "error_msg": str(e)
                        }
                    )

        if len(self.evaluation_metrics['models']) < 1:
            self.training_output = construct_training_output(
                category=Recommendation_Feature.REFERENCE_CUSTOMER.name)
            return self.evaluation_metrics, self.training_output
        else:
            best_model_info = {
                'model_name': Recommendation_Feature.REFERENCE_CUSTOMER.name,
                'model_object': self.evaluation_metrics['models'][0]['model_object'],
                'stats': self.evaluation_metrics['models'][0]['stats']
            }
            self.training_output = construct_training_output(category=Recommendation_Feature.REFERENCE_CUSTOMER.name,
                                                             best_model_info=best_model_info)
            self.training_output.status = constants.Status.SUCCESS.value
        for model in self.evaluation_metrics['models']:
            model.pop('model_object')
        return self.evaluation_metrics, self.training_output

    def split(self, *args):
        pass

    def get_best_model(self):
        pass

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        """
        Generates predictions for the Reference Customer recommendation feature.

        Args:
        - training_output (Output): The output from the training phase, containing the trained model information.
        - prediction_input (PredictionInput): The input data for generating predictions.

        Returns:
        - dict: A dictionary containing the prediction output.
        """
        prediction_results = {"status": "success"}
        result = predictor(
            training_output.model_names[Recommendation_Feature.REFERENCE_CUSTOMER.name].model_object,
            training_output.model_names[Recommendation_Feature.REASONING_MODEL.name].model_object,
            prediction_input=prediction_input,
            reference_customer=True
        )
        for item in result:
            if 'purchase_probability' in item:
                del item['purchase_probability']
        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results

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
        - category: The category of the model.
        - model_name: The name of the model.
        - evaluator: The evaluator to use.
        - **model_kwargs: Additional keyword arguments for the model.

        Returns:
        - dict: A dictionary containing model training statistics and the trained model object.
        """
        # Initialize Reference customer model

        # Start tracking memory and training time
        tracemalloc.start()
        training_start_time = time.time()
        processed_input = model_kwargs.get('processed_input')

        # Train the model
        reference_customer_model = model.train(processed_input=processed_input)

        # Get peak memory usage, stop tracking memory and time
        training_end_time = time.time()
        peak_memory = get_memory_usage()
        tracemalloc.stop()

        return {
            "model": "REFERENCE_CUSTOMER",
            "stats": {
                "time_taken_for_training": round(training_end_time - training_start_time, 4),
                "peak_memory": peak_memory
            },
            "model_object": reference_customer_model
        }

    def retrain(self, *args):
        pass

import time
import tracemalloc

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import _SUMMARY_MODELS
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import Output, ModelInfo, PerformanceMetrics
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.utils import constants

logger = ReasLogger("SummaryGenerator")


class Summary(Abstract):

    def __init__(self, processed_input: InputProcessor = None):
        super().__init__()
        self.evaluation_metrics = {
            "type": Recommendation_Feature.SUMMARY.name,
            "models": [],
            "message": []
        }
        self.processed_input = processed_input
        self.training_output = None
        self.models_to_run = [member.name for member in _SUMMARY_MODELS]

    def train(self):
        # model = _SUMMARY_MODELS.SUMMARY_MODEL
        #
        # # self.training_output = ModelInfo(category=Recommendation_Feature.SUMMARY.name,
        # #                                  model_name=model.name,
        # #                                  model_object=None,
        # #                                  performance_metrics=PerformanceMetrics(
        # #                                      evaluation_metrics=None,
        # #                                      stats=None
        # #                                  ))
        # self.training_output.status = constants.Status.SUCCESS.value
        # return self.evaluation_metrics, self.training_output
        """
        Trains the models specified in models_to_run on the pre-processed data.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """
        for model in _SUMMARY_MODELS:
            if model.name in self.models_to_run:
                logger.info('Summary model training started')
                try:
                    summary_evals = self.execute(model=model.value(), category=None,
                                                 model_name=None, evaluator=None,
                                                 processed_input=self.processed_input)
                    if isinstance(summary_evals, str):
                        raise Exception(summary_evals)
                    self.evaluation_metrics['models'].append(summary_evals)
                    logger.info('Summary model successfully trained')
                except Exception as e:
                    logger.exception(
                        f'Summary model encountered and error during training prcoess.\n{e}')
                    self.evaluation_metrics['message'].append(
                        {
                            "model": model.name,
                            "error_msg": str(e)
                        }
                    )

        if len(self.evaluation_metrics['models']) < 1:
            self.training_output = construct_training_output(
                category=Recommendation_Feature.SUMMARY.name)
            return self.evaluation_metrics, self.training_output
        else:
            best_model_info = {
                'model_name': Recommendation_Feature.SUMMARY.name,
                'model_object': self.evaluation_metrics['models'][0]['model_object'],
                'stats': self.evaluation_metrics['models'][0]['stats']
            }
            self.training_output = construct_training_output(category=Recommendation_Feature.SUMMARY.name,
                                                             best_model_info=best_model_info)
            self.training_output.status = constants.Status.SUCCESS.value
        for model in self.evaluation_metrics['models']:
            model.pop('model_object')
        return self.evaluation_metrics, self.training_output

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
        summary_model = model.train(processed_input=processed_input)

        # Get peak memory usage, stop tracking memory and time
        training_end_time = time.time()
        peak_memory = get_memory_usage()
        tracemalloc.stop()

        return {
            "model": "SUMMARY",
            "stats": {
                "time_taken_for_training": round(training_end_time - training_start_time, 4),
                "peak_memory": peak_memory
            },
            "model_object": summary_model
        }

    def retrain(self, *args):
        pass

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        prediction_results = {"status": "success"}
        result = training_output.model_names[Recommendation_Feature.SUMMARY.name].model_object.predict(prediction_input=prediction_input, training_output=training_output)
        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results

    def split(self):
        pass

    def get_best_model(self):
        pass

    def pre_process(self):
        pass


"""
prediction input
category: fb/..
model: obj
model_name: name (str)
reference customer model: model
model prediction outputs: 
"""

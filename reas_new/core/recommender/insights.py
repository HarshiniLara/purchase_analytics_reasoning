"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import time
import tracemalloc

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import _REASONING_MODEL
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.reasoning_finder import ReasoningFinder
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput

logger = ReasLogger("Insights")


class Insights(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in _REASONING_MODEL]):
        super().__init__()
        self.evaluation_metrics = {
            "type": Recommendation_Feature.REASONING_MODEL.name,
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

    def pre_process(self):
        pass

    def train(self):
        self.pre_process()
        for model in _REASONING_MODEL:
            if model.name == 'REASONING_MODEL':
                logger.info('Reasoning model training started')
                try:
                    reasoning_score_model_evals = self.execute(model=model.value, category="None", evaluator=None,
                                                               model_name="None",
                                                               processed_input=self.processed_input)
                    if isinstance(reasoning_score_model_evals, str):
                        raise Exception(reasoning_score_model_evals)
                    self.evaluation_metrics['models'].append(reasoning_score_model_evals)
                    logger.info('Reasoning score model successfully trained')
                except Exception as e:
                    logger.exception(f'Reasoning score model encountered and error during training prcoess.\n{e}')
                    self.evaluation_metrics['message'].append(
                        {
                            "model": model,
                            "error_msg": str(e)
                        }
                    )

        if len(self.evaluation_metrics['models']) < 1:
            self.training_output = construct_training_output(category=Recommendation_Feature.REASONING_MODEL.name)
            return self.evaluation_metrics, self.training_output
        else:
            self.training_output = construct_training_output(
                category=Recommendation_Feature.REASONING_MODEL.name,
                best_model_info={
                    'model_name': 'Reasoning Model',
                    'model_object': self.evaluation_metrics['models'][0]['model_object'],
                    'stats': self.evaluation_metrics['models'][0]['stats'],
                    'score_info': {}
                }
            )
            self.training_output.status = constants.Status.SUCCESS.value
        for model in self.evaluation_metrics['models']:
            model.pop('model_object')
        return self.evaluation_metrics, self.training_output

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        prediction_results = {"status": "success"}
        result = predictor(
            training_output.model_names[Recommendation_Feature.REASONING_MODEL.name].model_object,
            prediction_input=prediction_input
        )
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
        processed_input = model_kwargs.get('processed_input')
        try:
            # Initialize DIN model object
            model = model(processed_input)

            # Start tracking memory and training time
            tracemalloc.start()
            training_start_time = time.time()

            # Train the model
            reasoning_finder = model.train()

            # Get peak memory usage, stop tracking memory and time
            training_end_time = time.time()
            peak_memory = get_memory_usage()
            tracemalloc.stop()
            return {
                "model": "REASONING_MODEL",
                "stats": {
                    "time_taken_for_training": round(training_end_time - training_start_time, 4),
                    "peak_memory": peak_memory
                },
                "model_object": reasoning_finder
            }
        except Exception as e:
            return str(e)




    def retrain(self, *args):
        pass

    def split(self):
        pass

    def get_best_model(self, *args):
        pass

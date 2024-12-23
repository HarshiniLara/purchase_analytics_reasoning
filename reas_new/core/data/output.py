"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   15/01/24

"""
from reas_new.core.utils import constants
from reas_new.core.utils.constants import Recommendation_Feature


class PerformanceMetrics:
    def __init__(self, evaluation_metrics, stats):
        self.evaluation_metrics = evaluation_metrics
        self.stats = stats


class ModelInfo:
    def __init__(
            self,
            status: str = constants.Status.FAILURE.value,
            category: str = None,
            model_name: str = None,
            model_object=None,
            performance_metrics: PerformanceMetrics = None,
    ):
        self.status = status
        self.category = category
        self.model_name = model_name
        self.model_object = model_object
        self.performance_metrics = performance_metrics


class Output:

    def __init__(self, status: str = constants.Status.SUCCESS.value):
        self.status = status
        self.multi_model_info = None
        self.multi_model_run_time = None
        self.model_names = {}

    def set_model_names(self, recommender_type, model_training_output):
        self.model_names[recommender_type] = model_training_output

    def set_status(self, value):
        self.status = value

    def get_status(self):
        return self.status

    def set_multi_model_info(self, multi_model_info):
        self.multi_model_info = multi_model_info

    def get_multi_model_info(self):
        return self.multi_model_info

    def set_multi_model_run_time(self, runtime: float):
        self.multi_model_run_time = runtime

    def get_multi_model_run_time(self):
        return self.multi_model_run_time

    def set_multi_model_name(self, multi_model_name: dict):
        self.model_names = multi_model_name

    def get_multi_model_name(self):
        return self.model_names
################################################################################################################
# status = Status.SUCCESS
#
# # Sample model details
# first_buy_details = ModelInfo(category=Recommender.FIRST_BUY, model_class="FirstBuyModel", evaluation_metrics={"accuracy": 0.85})
# frequently_bought_together_details = ModelInfo(category=Recommender.FREQUENT_BUY, model_class="FrequentBuyModel", evaluation_metrics={"precision": 0.78})
# customer_who_bought_also_bought_details = ModelInfo(category=Recommender.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT, model_class="CustomerWhoBoughtAlsoBoughtModel", evaluation_metrics={"recall": 0.92})
# next_buy_details = ModelInfo(category=Recommender.NEXT_BUY, model_class="NextBuyModel", evaluation_metrics={"f1_score": 0.89})
# re_buy_details = ModelInfo(category=Recommender.RE_BUY, model_class="ReBuyModel", evaluation_metrics={"precision": 0.75})
#
# # Create a sample ReasTrainingOutput instance
# sample_output = ReasTrainingOutput(status=status)
# sample_output.set_first_buy(first_buy_details)
# sample_output.set_frequently_bought_together(frequently_bought_together_details)
# sample_output.set_customer_who_bought_also_bought(customer_who_bought_also_bought_details)
# sample_output.set_next_buy(next_buy_details)
# sample_output.set_rebuy(re_buy_details)
#
# # Print the sample output
# print(sample_output.__dict__)

################################################################################################################

"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import src.PurchaseAnalytics.reas_new.core.utils.converter
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.pareto_ranker import ParetoOptimality
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.purchase_probability import PurchaseProbability
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import _FIRST_BUY_MODELS, RecommenderModel
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor, trainer
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput, TrainTestSplit, DataStore
from sklearn.model_selection import train_test_split

logger = ReasLogger("FirstBuy")


class FirstBuy(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in RecommenderModel.FIRST_BUY.value]):
        self.evaluation_metrics = {
            "type": Recommendation_Feature.FIRST_BUY.name,
            "models": [],
            "message": []
        }
        self.processed_input = processed_input
        self.splitted_input: SplittedInput = None
        self.models_to_run = models_to_run
        self.training_output: ModelInfo = None
        self.transaction_data = None
        self.product_data = None
        self.userdata = None
        self.best_model_info = None

        super().__init__()

    def pre_process(self):
        """
        Pre-processes the data before training.

        Returns:
        - Tuple: A tuple containing evaluation metrics and training output.
        """
        self.split()

    def train(self):
        """
        Trains the recommendation models.

        Returns:
        - Tuple: A tuple containing evaluation metrics and training output.
        """
        for model in _FIRST_BUY_MODELS:
            if model.name in self.models_to_run:
                try:
                    self.pre_process()
                    if self.splitted_input is None:
                        raise Exception("Insufficient data for training First Buy")
                    logger.info(f'{model.name} training started')
                    model_evals = trainer(model=model.value, category=Recommendation_Feature.FIRST_BUY.name,
                                          model_name=model.name, splitted_input=self.splitted_input,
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
            self.training_output = construct_training_output(category=Recommendation_Feature.FIRST_BUY.name)
            for model in self.evaluation_metrics['models']:
                model.pop('model_object')
            return self.evaluation_metrics, self.training_output

        try:
            self.get_best_model()
            self.training_output = construct_training_output(category=Recommendation_Feature.FIRST_BUY.name,
                                                             best_model_info=self.best_model_info
                                                             )
            self.training_output.status = constants.Status.SUCCESS.value
        except Exception as e:
            logger.exception(f'Problem occurred while ranking the models:\n{e}')
            self.training_output = construct_training_output(category=Recommendation_Feature.FIRST_BUY.name)

        for model in self.evaluation_metrics['models']:
            model.pop('model_object')

        return self.evaluation_metrics, self.training_output

    def split(self):
        """
        Splits the data into training and testing sets.
        """
        self.userdata = self.processed_input.get_user().get_dataset()
        self.product_data = self.processed_input.get_product().get_dataset()
        self.transaction_data = self.processed_input.get_transaction().get_transaction_data().get_dataset()
        self.splitted_input = SplittedInput()
        fb_split_dict = self.__split_for_first_buy()
        if fb_split_dict is None:
            self.splitted_input = None
            return
        self.splitted_input.set_first_buy_split(
            TrainTestSplit(
                status=constants.Status.SUCCESS.name,
                train_split=DataStore(
                    transaction_data=
                    fb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.TRANSACTION_SPLIT],
                    user_data=
                    fb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.USER_SPLIT],
                    product_data=
                    fb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.PRODUCT_SPLIT]
                ),
                test_split=DataStore(
                    transaction_data=
                    fb_split_dict[constants.SPLIT_INFO][constants.TEST_SPLIT][
                        constants.TRANSACTION_SPLIT],
                ),
                category=Recommendation_Feature.FIRST_BUY.name
            )
        )

    def get_best_model(self):
        """
        Calculates aggregated scores for FirstBuy recommendation algorithms.

        Args:
        models (dict): Dictionary containing models and their scores.

        Returns:
        dict: Dictionary containing aggregated scores.
        """

        scores = []
        model_references = []
        scalability_stats_len = 0

        for score in self.evaluation_metrics[constants.MODELS]:
            # Calculate score-info
            accuracy = score[constants.SCORE_INFO][constants.ACCURACY] if \
                score[constants.SCORE_INFO][constants.ACCURACY] else 0
            coverage = score[constants.SCORE_INFO][constants.COVERAGE] if \
                score[constants.SCORE_INFO][constants.COVERAGE] else 0
            ndcg_at_k = score[constants.SCORE_INFO][constants.NDCG] if \
                score[constants.SCORE_INFO][constants.NDCG] else 0

            stats_values = [1 / (float(val) + 0.0001) for val in score[constants.STATS].values()]

            scalability_stats_len = len(stats_values)
            combined_metrics = [accuracy, coverage, ndcg_at_k] + stats_values
            scores.append(combined_metrics)
            model_references.append(score)

        # Use ParetoOptimality to find and rank the Pareto front
        weights = [1, 1, 1] + [1] * scalability_stats_len
        pareto_optimizer = ParetoOptimality(data_points=scores, weights=weights)
        pareto_front = pareto_optimizer.find_pareto_front()

        # Retrieve the best model based on the Pareto front
        best_model_index = scores.index(pareto_front[0])
        best_model = model_references[best_model_index]

        self.best_model_info = {
            constants.MODEL_NAME: best_model[constants.MODEL],
            constants.MODEL_OBJECT: best_model[constants.MODEL_OBJECT],
            constants.MODEL_SCORE: abs(sum(pareto_front[0])),
            constants.SCORE_INFO: best_model[constants.SCORE_INFO],
            constants.STATS: best_model[constants.STATS]
        }

        return self.best_model_info

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ) -> dict:
        prediction_results = {"status": "success"}
        result = predictor(
            training_output.model_names[Recommendation_Feature.FIRST_BUY.name].model_object,
            prediction_input=prediction_input
        )
        print(f"prediction_results - {result}")
        if result is None or len(result) == 0:
            prediction_results['results'] = []
            return prediction_results
        reasoning_model = training_output.model_names[Recommendation_Feature.REASONING_MODEL.name].model_object
        for item in result:
            recommended_products = item.get('reas_recommended_products')
            user_id = item.get('reas_user_id')
            if recommended_products is not None:
                item['purchase_probability'] = PurchaseProbability().predict(reasoning_model, user_id, recommended_products)

        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results

    def __split_for_first_buy(self):
        """
        Splits the data into training and testing sets based on the first transaction for each user.

        Returns:
        dict: Dictionary containing training and testing data split information.

        """
        df_sorted = self.transaction_data.copy()

        if len(set(df_sorted[constants.REAS_USER_ID_COLUMN].tolist())) < 3:
            return None

        first_transaction_df = df_sorted.groupby(constants.REAS_USER_ID_COLUMN).first().reset_index()

        train_df, test_df = train_test_split(first_transaction_df, test_size=0.2, random_state=42)

        test_df[constants.REAS_PRODUCT_ID_COLUMN] = test_df[
            constants.REAS_PRODUCT_ID_COLUMN].apply(lambda x: x if isinstance(x, list) else [x])

        return src.PurchaseAnalytics.reas_new.core.utils.converter.set_output_dict(
            category_type=Recommendation_Feature.FIRST_BUY.name,
            train_user_df=self.userdata,
            train_df=train_df[[constants.REAS_USER_ID_COLUMN,
                               constants.REAS_PRODUCT_ID_COLUMN,
                               constants.REAS_TRANSACTION_DATE_COLUMN]],
            train_product_df=self.product_data,
            test_df=test_df[[constants.REAS_USER_ID_COLUMN,
                             constants.REAS_PRODUCT_ID_COLUMN,
                             constants.REAS_TRANSACTION_DATE_COLUMN]]
        )

    def retrain(self, *args):
        pass

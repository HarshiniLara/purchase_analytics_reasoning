"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
import src.PurchaseAnalytics.reas_new.core.utils.converter
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.pareto_ranker import ParetoOptimality
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import RecommenderModel, \
    _NEXT_BUY_MODELS
from src.PurchaseAnalytics.reas_new.core.operations.metrics import Metrics
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor, trainer
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output, PerformanceMetrics
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput, TrainTestSplit, DataStore
from sklearn.model_selection import train_test_split
import pandas as pd

logger = ReasLogger("NextBuy")


class NextBuy(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in RecommenderModel.NEXT_BUY.value]):
        """
        Initializes the NextBuy class with the given parameters.

        Args:
        - processed_input (InputProcessor, optional): The processed input data.
        - models_to_run (list, optional): List of models to run. Defaults to all models in RecommenderModel.NEXT_BUY.
        """
        self.evaluation_metrics = {
            "type": Recommendation_Feature.NEXT_BUY.name,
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
        Pre-processes the input data and splits it for training and testing.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """
        try:
            self.split()
        except Exception as e:
            logger.exception(f"exception while splitting input data for frequent buy - {e}")
            self.evaluation_metrics['message'] = [
                {
                    "model": model.name,
                    "error_msg": "No dataset found in REAS Frequently bought split"
                } for model in _NEXT_BUY_MODELS]

    def train(self):
        """
        Trains the models specified in models_to_run on the pre-processed data.

        Returns:
        - dict: Evaluation metrics.
        - ModelInfo: Training output information.
        """

        for model in _NEXT_BUY_MODELS:
            if model.name in self.models_to_run:
                try:
                    self.pre_process()
                    if self.splitted_input is None:
                        raise Exception(f"Insufficient transaction data for training Next Buy")
                    logger.info(f'{model.name} training started')
                    model_evals = trainer(model=model.value, category=Recommendation_Feature.NEXT_BUY.name,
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
            self.training_output = ModelInfo(category=Recommendation_Feature.NEXT_BUY.name,
                                             model_name=self.best_model_info,
                                             model_object=None,
                                             performance_metrics=PerformanceMetrics(
                                                 evaluation_metrics=self.best_model_info,
                                                 stats=self.best_model_info
                                             ))
            for model in self.evaluation_metrics['models']:
                model.pop('model_object')
            return self.evaluation_metrics, self.training_output

        try:
            self.get_best_model()
            self.training_output = construct_training_output(category=Recommendation_Feature.NEXT_BUY.name,
                                                             best_model_info=self.best_model_info
                                                             )
            self.training_output.status = constants.Status.SUCCESS.value
        except Exception as e:
            logger.exception(f'Problem occurred while ranking the models:\n{e}')
            self.training_output = construct_training_output(category=Recommendation_Feature.NEXT_BUY.name)

        for model in self.evaluation_metrics['models']:
            model.pop('model_object')

        return self.evaluation_metrics, self.training_output

    def split(self):
        """
        Splits the data into training and testing sets.

        Retrieves the dataset from processed_input and splits it according to the requirements of the Next Buy feature.
        """
        self.userdata = self.processed_input.get_user().get_dataset()
        self.product_data = self.processed_input.get_product().get_dataset()
        self.transaction_data = self.processed_input.get_transaction().get_transaction_data().get_dataset()
        self.splitted_input = SplittedInput()
        try:
            nb_split_dict = self.__split_for_next_buy()
        except Exception as e:
            logger.exception(f"Exception in train/test split : {e}")
            self.splitted_input = None
            return
        self.splitted_input.set_next_buy_split(
            TrainTestSplit(
                status=constants.Status.SUCCESS.name,
                train_split=DataStore(
                    transaction_data=
                    nb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.TRANSACTION_SPLIT],
                    user_data=
                    nb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.USER_SPLIT],
                    product_data=
                    nb_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.PRODUCT_SPLIT]
                ),
                test_split=DataStore(
                    transaction_data=
                    nb_split_dict[constants.SPLIT_INFO][constants.TEST_SPLIT][
                        constants.TRANSACTION_SPLIT]
                ),
                category=Recommendation_Feature.NEXT_BUY.name
            )
        )

    def get_best_model(self):
        """
        Calculates aggregated scores for NextBuy recommendation algorithms.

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
            training_output.model_names[Recommendation_Feature.NEXT_BUY.name].model_object,
            training_output.model_names[Recommendation_Feature.REASONING_MODEL.name].model_object,
            prediction_input=prediction_input
        )
        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results
    def __split_for_next_buy(self):

        """
        Splits the transaction data into training and testing sets based on the number of purchases made by each user.
        Users with at least two purchases are considered for training, while users with only one purchase are included
        in the training set as prior data. The testing set consists of the last purchase made by each user.

        Returns:
        dict: A dictionary containing information about the train and test splits, including user data, transaction data,
        and product data.

        """
        grouped_data = self.transaction_data.sort_values(constants.REAS_TRANSACTION_DATE_COLUMN).groupby(
            constants.REAS_USER_ID_COLUMN)[constants.REAS_PRODUCT_ID_COLUMN].agg(
            list).reset_index()

        split_input_data = grouped_data[grouped_data[constants.REAS_PRODUCT_ID_COLUMN].apply(len) >= 2]
        train_prior = grouped_data[grouped_data[constants.REAS_PRODUCT_ID_COLUMN].apply(len) < 2]

        if len(set(split_input_data[constants.REAS_USER_ID_COLUMN].tolist())) < 3:
            raise Exception("Not enough users to train for next_buy")

        train_data, test_data = train_test_split(split_input_data, test_size=0.3, random_state=42)

        test_data_last_product = test_data.copy()
        test_data_last_product[constants.REAS_PRODUCT_ID_COLUMN] = test_data_last_product[
            constants.REAS_PRODUCT_ID_COLUMN].apply(lambda x: [x[-1]])
        test_data[constants.REAS_PRODUCT_ID_COLUMN] = test_data[
            constants.REAS_PRODUCT_ID_COLUMN].apply(lambda x: x[:-1])

        test_data = test_data.rename(columns={
            constants.REAS_PRODUCT_ID_COLUMN: constants.PREDICTION_INPUT_SEQUENCE})
        train_data = pd.concat([train_data, train_prior], ignore_index=True)
        test_data_last_product = pd.merge(test_data, test_data_last_product,
                                          on=constants.REAS_USER_ID_COLUMN,
                                          how=constants.LEFT_JOIN)

        return src.PurchaseAnalytics.reas_new.core.utils.converter.set_output_dict(
            category_type=Recommendation_Feature.NEXT_BUY.name,
            train_user_df=self.userdata,
            train_df=self.__format_train_data(train_data),
            train_product_df=self.product_data,
            test_df=test_data_last_product,
        )

    def __format_train_data(self, train):
        """
        Post-processes the train data to ensure proper formatting for model training.

        Args:
        train (pd.DataFrame): Training data before processing.

        Returns:
        pd.DataFrame: Processed training data.
        """
        train = train.groupby(constants.REAS_USER_ID_COLUMN)[
            constants.REAS_PRODUCT_ID_COLUMN].apply(
            lambda x: pd.Series(x).explode()).reset_index()
        train_data = pd.merge(train, self.transaction_data, on=[constants.REAS_USER_ID_COLUMN,
                                                                constants.REAS_PRODUCT_ID_COLUMN],
                              how=constants.LEFT_JOIN)

        train_data = train_data[
            [constants.REAS_USER_ID_COLUMN, constants.REAS_PRODUCT_ID_COLUMN,
             constants.REAS_TRANSACTION_DATE_COLUMN]]
        train_data.drop_duplicates(inplace=True)
        return train_data

    def retrain(self, *args):
        pass

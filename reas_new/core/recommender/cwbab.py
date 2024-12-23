"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""

import pandas as pd
from sklearn.model_selection import train_test_split

import src.PurchaseAnalytics.reas_new.core.utils.converter
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.pareto_ranker import ParetoOptimality
from src.PurchaseAnalytics.reas_new.core.config.recommender_model import RecommenderModel, \
    _CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT_MODELS
from src.PurchaseAnalytics.reas_new.core.operations.handler import predictor, trainer
from src.PurchaseAnalytics.reas_new.core.recommender.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, construct_training_output
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.output import ModelInfo, Output, PerformanceMetrics
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput, TrainTestSplit, DataStore

logger = ReasLogger("Cwbab")


class Cwbab(Abstract):

    def __init__(self, processed_input: InputProcessor = None,
                 models_to_run: list = [member.name for member in
                                        RecommenderModel.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.value]):

        self.evaluation_metrics = {
            "type": Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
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
        Pre-process the input data.

        If the input data is already split, return an error message.
        Otherwise, split the data.

        Returns:
        - tuple: (evaluation_metrics, training_output) containing the evaluation metrics and training output.
        """
        try:
            self.split()
        except Exception as e:
            logger.exception(f"exception while splitting input data for frequent buy - {e}")
            self.evaluation_metrics['message'] = [
                {
                    "model": model.name,
                    "error_msg": "No dataset found in REAS Frequently bought split"
                } for model in _CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT_MODELS]

    def train(self):
        """
        Train the recommendation models.

        Pre-process the data and then train each model in the list of models to run.
        Collect evaluation metrics and determine the best model.

        Returns:
        - tuple: (evaluation_metrics, training_output) containing the evaluation metrics and training output.
        """

        for model in _CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT_MODELS:
            if model.name in self.models_to_run:
                try:
                    self.pre_process()
                    if self.splitted_input is None:
                        raise Exception(f"Insufficient transaction data for training Customer who bought also bought")
                    logger.info(f'{model.name} training started')
                    model_evals = trainer(model=model.value,
                                          category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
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
            self.training_output = ModelInfo(category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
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
            self.training_output = construct_training_output(
                category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
                best_model_info=self.best_model_info
            )
            self.training_output.status = constants.Status.SUCCESS.value
        except Exception as e:
            logger.exception(f'Problem occurred while ranking the models:\n{e}')
            self.training_output = construct_training_output(
                category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name)

        for model in self.evaluation_metrics['models']:
            model.pop('model_object')

        return self.evaluation_metrics, self.training_output

    def split(self):
        """
        Split the input data for training and testing.

        The data is split into user, product, and transaction data.
        """
        self.userdata = self.processed_input.get_user().get_dataset()
        self.product_data = self.processed_input.get_product().get_dataset()
        self.transaction_data = self.processed_input.get_transaction().get_transaction_data().get_dataset()
        self.splitted_input = SplittedInput()
        try:
            cwbab_split_dict = self.__split_for_copurchase()
        except Exception as e:
            logger.exception(f"Exception in train/test split : {e}")
            self.splitted_input = None
            return
        self.splitted_input.set_customer_who_bought_also_bought_split(
            TrainTestSplit(
                status=constants.Status.SUCCESS.name,
                train_split=DataStore(
                    transaction_data=
                    cwbab_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.TRANSACTION_SPLIT],
                    user_data=
                    cwbab_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.USER_SPLIT],
                    product_data=
                    cwbab_split_dict[constants.SPLIT_INFO][constants.TRAIN_SPLIT][
                        constants.PRODUCT_SPLIT]
                ),
                test_split=DataStore(
                    transaction_data=
                    cwbab_split_dict[constants.SPLIT_INFO][constants.TEST_SPLIT][
                        constants.TRANSACTION_SPLIT],
                ),
                category=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name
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
            precision = score[constants.SCORE_INFO][constants.PRECISION] if \
                score[constants.SCORE_INFO][constants.PRECISION] else 0
            recall = score[constants.SCORE_INFO][constants.RECALL] if \
                score[constants.SCORE_INFO][constants.RECALL] else 0
            coverage = score[constants.SCORE_INFO][constants.COVERAGE] if \
                score[constants.SCORE_INFO][constants.COVERAGE] else 0
            ndcg_at_k = score[constants.SCORE_INFO][constants.NDCG] if \
                score[constants.SCORE_INFO][constants.NDCG] else 0

            # Calculate stats score (equal importance)
            stats_values = [1 / (float(val) + 0.0001) for val in score[constants.STATS].values()]

            scalability_stats_len = len(stats_values)
            combined_metrics = [precision, recall, coverage, ndcg_at_k] + stats_values
            scores.append(combined_metrics)
            model_references.append(score)

        # Use ParetoOptimality to find and rank the Pareto front
        weights = [1, 1, 1, 1] + [1] * scalability_stats_len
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
        """
        Generates predictions for the Customer Who Bought Also Bought (CWBAB) recommendation feature.

        Args:
        - training_output (Output): The output from the model training phase containing the trained model.
        - prediction_input (PredictionInput): The input data for generating predictions.

        Returns:
        - dict: A dictionary containing the predictions. The structure includes:
            - constants.PREDICTIONS: A key holding another dictionary where the key is the recommendation feature name
              (in this case, CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT) and the value is the output from the predictor function.
        """
        prediction_results = {"status": "success"}
        result = predictor(
            training_output.model_names[Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name].model_object,
            training_output.model_names[Recommendation_Feature.REASONING_MODEL.name].model_object,
            prediction_input=prediction_input
        )
        prediction_results['results'] = result
        if isinstance(result, str):
            prediction_results['status'] = 'failure'
        return prediction_results

    def __split_for_copurchase(self):
        """
        Splits transaction data based on co-purchased products to determine user purchasing behavior patterns.

        Returns:
        dict: Dictionary containing training and testing data split information.
        """
        grouped_data = self.transaction_data.sort_values(constants.REAS_TRANSACTION_DATE_COLUMN).groupby(
            constants.REAS_USER_ID_COLUMN)[constants.REAS_PRODUCT_ID_COLUMN].agg(
            list).reset_index()

        train_data, test_data_last_product = self.__generic_copurchase_splitter(grouped_data)

        return src.PurchaseAnalytics.reas_new.core.utils.converter.set_output_dict(
            category_type=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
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

    def __generic_copurchase_splitter(self, grouped_data):

        """
        Generic method to split purchase data into training and testing sets for models based on user-item interactions.

        Args:
        grouped_data (pd.DataFrame): Data grouped by user and products.

        Returns:
        tuple: Contains train_data and test_data_last_product dataframes.
        """

        split_input_data = grouped_data[grouped_data[constants.REAS_PRODUCT_ID_COLUMN].apply(len) >= 2]
        train_prior = grouped_data[grouped_data[constants.REAS_PRODUCT_ID_COLUMN].apply(len) < 2]

        if len(set(split_input_data[constants.REAS_USER_ID_COLUMN].tolist())) < 3:
            raise Exception("Not enough users to train for cwbab")

        train_data, test_data = train_test_split(split_input_data, test_size=0.3, random_state=42)

        test_data_last_product = test_data.copy()
        test_data_last_product[constants.REAS_PRODUCT_ID_COLUMN] = test_data_last_product[
            constants.REAS_PRODUCT_ID_COLUMN].apply(lambda x: x[-1])
        test_data[constants.REAS_PRODUCT_ID_COLUMN] = test_data[
            constants.REAS_PRODUCT_ID_COLUMN].apply(lambda x: x[:-1])

        test_data_last_product = test_data_last_product.rename(columns={
            constants.REAS_PRODUCT_ID_COLUMN: constants.PREDICTION_INPUT})
        train_data = pd.concat([train_data, train_prior], ignore_index=True)
        test_data_last_product = pd.merge(test_data, test_data_last_product,
                                          on=constants.REAS_USER_ID_COLUMN,
                                          how=constants.LEFT_JOIN)
        return train_data, test_data_last_product

    def retrain(self, *args):
        pass

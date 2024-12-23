import datetime
import time
import pandas as pd
import numpy as np

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.data.dataset import Dataset
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.transaction import Transaction
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.trend_analyzer import TrendAnalyzer
from src.PurchaseAnalytics.reas_new.core.utils import constants as const
import logging
from datetime import datetime


def convert_datetime_to_epoch_millis(dt):
    """ It converts the datetime object into epoch milliseconds """
    epoch = datetime.utcfromtimestamp(0)
    return int((dt - epoch).total_seconds() * 1000.0)


class ReasoningFinder(Abstract):
    def __init__(self, MlInput):
        super().__init__()
        """ MlInput is an object, it contains Input datas """
        self.user_id_column = MlInput.get_transaction().get_user_column()
        self.product_id_column = MlInput.get_transaction().get_product_column()
        self.time_column = MlInput.get_transaction().get_time_stamp_column()
        self.transaction_df = MlInput.get_transaction().get_transaction_data().get_dataset()
        self.transaction_df[self.time_column] = pd.to_datetime(self.transaction_df[self.time_column])
        self.transaction_df[self.time_column] = self.transaction_df[self.time_column].apply(
            lambda x: convert_datetime_to_epoch_millis(x))

        self.USER_SCORE_BASED_ON_TRANSACTION_DATA = dict()
        self.PRODUCT_SCORE_BASED_ON_TRANSACTION_DATA = dict()
        self.CHOICE_SCORE = dict()
        self.TRENDING_SCORE = dict()
        self.IMPACT_SCORE = dict()

    @staticmethod
    def __validate_parameters(required_columns, df_columns):
        """ Check the required columns are in the input dataset """
        for col in required_columns:
            if col not in df_columns:
                raise ValueError(f'{col} not in given dataframe')

    @staticmethod
    def __validate_dataset(df):
        """ Check the dataset is valid """
        if not isinstance(df, pd.DataFrame):
            raise ValueError('Dataset is not in pd.DataFrame type')
        if df.empty or len(df) == 0:
            raise ValueError('DataFrame has no length or Empty DataFrame')

    def train(self):
        """
        USER_SCORE_BASED_ON_TRANSACTION_DATA -> individual spending behavior of Customer
            It is the average of number of transactions conducted by each user and the frequency of user's transactions
            exceed their overall average transaction value.

        PRODUCT_SCORE_BASED_ON_TRANSACTION_DATA -> market performance of the Product
            It is the average of total volume of transactions involving the product and the frequency at which a
            product's transactions exceed their overall average transaction of products.

        CHOICE_SCORE ->  product's reach and attractiveness to users
            It is the number of unique users who have purchased the product relative to the total user base.

        TRENDING_SCORE -> to capture the product's momentum in the market
            It is calculated through a detailed analysis of transaction volumes over specified periods.

        IMPACT_SCORE -> This score underlines the importance of product recommendations in driving sales.
            By quantifying the potential transactions missed, it showcases how recommendations can
            significantly influence consumer purchasing decisions.

        These metrics are range between 0 and 100.
        """
        train_start_time = time.time()
        user_id = self.user_id_column
        product_id = self.product_id_column
        time_column = self.time_column
        df = self.transaction_df
        required_columns = [user_id, product_id, time_column]
        self.__validate_dataset(df)
        self.__validate_parameters(required_columns, df.columns)

        logging.info(f'Reas: Reasoning:: Total Columns in given Dataset :{df.columns}')
        logging.info(f'Reas: Reasoning:: Columns [user_id, product_id, timecolumn]: {required_columns}')

        df_with_unique_transaction = df.groupby([user_id, time_column]).first().reset_index()
        total_transaction = len(df_with_unique_transaction)

        transaction_contribute_score_of_user = df_with_unique_transaction[user_id].value_counts(
            dropna=False) / total_transaction
        overall_transaction_compared_with_each_user_transaction_contribute = \
            transaction_contribute_score_of_user / transaction_contribute_score_of_user.mean()
        overall_transaction_contribute_of_user = np.exp(
            overall_transaction_compared_with_each_user_transaction_contribute) / np.exp(
            overall_transaction_compared_with_each_user_transaction_contribute).sum()

        user_score_based_on_transaction = np.divide(
            (transaction_contribute_score_of_user + overall_transaction_contribute_of_user), 2)
        user_score_based_on_transaction = user_score_based_on_transaction.mul(100)
        self.USER_SCORE_BASED_ON_TRANSACTION_DATA = user_score_based_on_transaction.to_dict()

        transaction_contribute_score_of_product = df[product_id].value_counts() / total_transaction
        overall_transaction_compared_with_each_product_transaction_contribute = \
            transaction_contribute_score_of_product / transaction_contribute_score_of_product.mean()
        overall_transaction_contribute_of_product = np.exp(
            overall_transaction_compared_with_each_product_transaction_contribute) / (np.exp(
            overall_transaction_compared_with_each_product_transaction_contribute).sum())

        product_based_on_transaction_data = np.divide(
            (transaction_contribute_score_of_product + overall_transaction_contribute_of_product), 2)
        product_based_on_transaction_data = product_based_on_transaction_data.mul(100)

        self.PRODUCT_SCORE_BASED_ON_TRANSACTION_DATA = product_based_on_transaction_data.to_dict()

        choice_score_of_product = \
            df.groupby(product_id).apply(lambda x: x[user_id].nunique()) / df[user_id].nunique()
        choice_score_of_product = choice_score_of_product.mul(100)

        self.CHOICE_SCORE = choice_score_of_product.to_dict()

        impact_score = np.divide(transaction_contribute_score_of_product.mul(100) + choice_score_of_product, 2)
        self.IMPACT_SCORE = impact_score.to_dict()

        trending_finder = pd.DataFrame()
        trending_finder[const.REAS_PRODUCT_ID_COLUMN] = df[product_id]
        trending_finder[const.TIMESTAMP_COLUMN] = df[
            self.time_column]  # need to change reas_timestamp for trend analyser
        start = time.time()
        trend = TrendAnalyzer()
        top_trender_df = trend.get_trending_dict(trending_finder)
        end = time.time()
        logging.info(f'Total time taken by trend score finder:{end - start}')
        self.TRENDING_SCORE = top_trender_df.set_index(const.REAS_PRODUCT_ID_COLUMN).to_dict()[
            const.TRENDING_PERCENTAGE]
        train_end_time = time.time()
        logging.info(f'Total time taken for Reasoning Finder Training {train_end_time - train_start_time}')
        self.user_id_column = None
        self.product_id_column = None
        self.time_column = None
        self.transaction_df = None
        return self

    def predict(self, prediction_input):
        """
            prediction_input  is an object, it contains prediction_input datas
            It returns -> pd.DataFrame()
                columns: ['user_id', 'product_id', 'metrics']
                    metrics -> dict()
                            {'user_score_based_on_transaction': 10,
                            'product_score_based_on_transaction': 10,
                            'product_choice_score': 10,
                            'trending_score_of_the_product': 10,
                            'ignoring_impact_score': 10
                            }

            """
        recommend_users = prediction_input.get_user_id()
        recommend_products = prediction_input.get_recommended_products()
        user_values = dict()
        for i in range(len(recommend_users)):
            recommend_product = recommend_products[i]
            recommend_user = recommend_users[i]
            product_values = dict()
            for product in recommend_product:
                values = dict()
                user_score = self.USER_SCORE_BASED_ON_TRANSACTION_DATA.get(recommend_user)
                values[const.USER_SCORE_BASED_ON_TRANSACTION] = user_score if user_score is not None else 0

                product_score = self.PRODUCT_SCORE_BASED_ON_TRANSACTION_DATA.get(product)
                values[const.PRODUCT_SCORE_BASED_ON_TRANSACTION] = product_score if product_score is not None else 0

                choice_score = self.CHOICE_SCORE.get(product)
                values[const.PRODUCT_CHOICE_SCORE] = choice_score if choice_score is not None else 0

                trending_score = self.TRENDING_SCORE.get(product)
                values[const.TRENDING_SCORE_OF_THE_PRODUCT] = trending_score if trending_score is not None else 0

                impact_score = self.IMPACT_SCORE.get(product)
                values[const.IGNORING_IMPACT_SCORE] = impact_score if impact_score is not None else 0

                product_values[product] = values
            user_values[recommend_user] = product_values

        dict_into_df = pd.DataFrame(user_values.items(),
                                    columns=[const.REAS_USER_ID_COLUMN, const.REAS_PRODUCT_ID_COLUMN_LIST])

        dict_into_df[const.REAS_PRODUCT_ID_COLUMN] = dict_into_df[const.REAS_PRODUCT_ID_COLUMN_LIST].apply(
            lambda x: list(x.keys()))

        dict_into_df[const.METRICS] = dict_into_df[const.REAS_PRODUCT_ID_COLUMN_LIST].apply(
            lambda x: list(x.values()))

        products_exploded_df = dict_into_df.explode(const.REAS_PRODUCT_ID_COLUMN).reset_index(drop=True)
        metrics_exploded_df = dict_into_df.explode(const.METRICS).reset_index(drop=True)
        products_exploded_df[const.METRICS] = metrics_exploded_df[const.METRICS]

        products_exploded_df.drop(columns=const.REAS_PRODUCT_ID_COLUMN_LIST, inplace=True)

        return products_exploded_df

    def retrain(self, *args):
        pass

    def pre_process(self):
        pass

# def sample_data1():
#     df = pd.read_csv('/Users/muthu-16104/Downloads/sample_dataset_preprocessing/daily_needs_sample_dataset_new.csv')
#     user_id_column = 'customer_id'
#     product_id_column = 'product_id'
#     transaction_id_column = 'transaction_id'
#
#     dataset = Dataset()
#     dataset.set_dataset(df)
#     dataset.set_unique_column(transaction_id_column)
#
#     transaction_data = Transaction()
#     transaction_data.set_user_column(user_id_column)
#     transaction_data.set_product_column(product_id_column)
#     transaction_data.set_time_stamp_column(None)
#     transaction_data.set_transaction_data(dataset)
#
#     input_ = Input()
#     input_.set_transaction(transaction_data)
#
#     input_value = InputProcessor(input_)
#
#     obj = ReasoningFinder(input_value)
#     obj.fit()
#     from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
#
#     prediction = PredictionInput()
#     prediction.set_user_id('customer_a')
#     prediction.set_recommended_products([4])
#
#     s = obj.predict(prediction)
#
#     # bulk
#     prediction = PredictionInput()
#     prediction.set_user_id(['customer_a', 'customer_d'])
#     prediction.set_recommended_products([[4], [5, 3]])
#     s = obj.predict(prediction, bulk=True)
#     print(s)
#
#
# def sample_data2():
#     df = pd.read_csv(
#         '/Users/muthu-16104/Downloads/transaction_dataset/sample_dataset_preprocessing/superstore_sales_data.csv')
#     df['Order Date'] = pd.to_datetime(df['Order Date'])
#     # df['Order Date'] = df['Order Date'].astype(np.int64)//1000000
#     user_id_column = 'Customer ID'
#     product_id_column = 'Product ID'
#     transaction_id_column = 'Order ID'
#     time_column = 'Order Date'
#
#     dataset = Dataset()
#     dataset.set_dataset(df)
#     dataset.set_unique_column(transaction_id_column)
#
#     transaction_data = Transaction()
#     transaction_data.set_user_column(user_id_column)
#     transaction_data.set_product_column(product_id_column)
#     transaction_data.set_time_stamp_column(time_column)
#     transaction_data.set_transaction_data(dataset)
#     start = time.time()
#     input_ = Input()
#     input_.set_transaction(transaction_data)
#
#     input_value = InputProcessor(input_)
#
#     obj = ReasoningFinder(input_value)
#     obj.train()
#     from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
#
#     prediction = PredictionInput()
#     prediction.set_user_id(['PG-'])
#     prediction.set_recommended_products([['OFF-FA-10003472']])
#
#     s = obj.predict(prediction)
#     print(s)
#
#     # bulk
#     prediction = PredictionInput()
#     prediction.set_user_id(['PG-18895', 'CW-11905'])
#     prediction.set_recommended_products([['OFF-FA-10003472'], ['OFF-FA-10003472', 'TEC-PH-10004774']])
#     s = obj.predict(prediction)
#     print(s)
#

# def sample_data():
#     date = ['2024-02-08', '2023-12-11', '2023-12-10']
#     user_id = [922871000008331473, 922871000008331491, 922871000008331491]
#     product_id = [922871000008331566, 922871000008331561, 922871000008331562]
#     columns = ['reas_timestamp', 'reas_user_id', 'reas_product_id']
#     df = pd.DataFrame()
#     df['user_id'] = user_id
#     df['date'] = date
#     df['product_id'] = product_id
#     print(df)
#     user_id_column = 'user_id'
#     product_id_column = 'product_id'
#     time_column = 'date'
#     df[time_column] = pd.to_datetime(df[time_column])
#
#     dataset = Dataset()
#     dataset.set_dataset(df)
#     dataset.set_unique_column(None)
#
#     transaction_data = Transaction()
#     transaction_data.set_user_column(user_id_column)
#     transaction_data.set_product_column(product_id_column)
#     transaction_data.set_time_stamp_column(time_column)
#     transaction_data.set_transaction_data(dataset)
#     start = time.time()
#     input_ = Input()
#     input_.set_transaction(transaction_data)
#
#     input_value = InputProcessor(input_)
#
#     obj = ReasoningFinder(input_value)
#     obj.fit()
#     from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
#
#     prediction = PredictionInput()
#     prediction.set_user_id(922871000008331473)
#     prediction.set_recommended_products([922871000008331566])
#
#     s = obj.predict(prediction)
#
#     print(s)
#
#
#
# #
# if __name__ == '__main__':
#     sample_data2()

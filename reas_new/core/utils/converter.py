"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   14/05/24

"""
import copy
import logging

import pandas as pd

from reas_new.core.utils.constants import Recommendation_Feature
from reas_new.core.data.input import Input
from reas_new.core.utils import constants
from reas_new.core.data.output import PerformanceMetrics, ModelInfo
from reas_new.core.data.prediction_input import PredictionInput
from reas_new.core.data.splitted_input import SplittedInput


# def prepare_training_output(
#         category: str = None,
#         best_model_name=None,
#         best_model_object=None,
#         best_model_evals: dict = None,
#         best_model_stats: dict = None
# ):
#     return ModelInfo(
#         category=category,
#         model_name=best_model_name,
#         model_object=best_model_object,
#         performance_metrics=PerformanceMetrics(
#             evaluation_metrics=best_model_evals,
#             stats=best_model_stats
#         )
#     )


def construct_training_output(
        category: str = None,
        best_model_info: dict = None
):
    return ModelInfo(
        category=category,
        model_name=best_model_info.get(constants.MODEL_NAME) if best_model_info is not None else None,
        model_object=best_model_info.get(constants.MODEL_OBJECT) if best_model_info is not None else None,
        performance_metrics=PerformanceMetrics(
            evaluation_metrics=best_model_info.get(constants.SCORE_INFO) if best_model_info is not None else None,
            stats=best_model_info.get(constants.STATS) if best_model_info is not None else None
        )
    )


class InputProcessor(Input):
    """
    A class to store Reas input data and manipulate the data without affecting actual Reas input data.
    """

    def __init__(self, reas_input: Input):
        super().__init__()
        self._convert_from_reas_input(reas_input)

    def _convert_from_reas_input(self, reas_input: Input):
        """
        Perform deep copy of reas input object to reas algorithm input object so that manipulating the dataframe columns in
        reas algorithm input does not affect the dataframe in reas input
        """
        self.set_user(copy.deepcopy(reas_input.get_user()))
        self.set_product(copy.deepcopy(reas_input.get_product()))
        self.set_transaction(copy.deepcopy(reas_input.get_transaction()))
        self.set_holidays(copy.deepcopy(reas_input.get_holidays()))

    def __preprocess_input_data(self):
        user_unique_column = self.get_user().get_unique_column()
        product_unique_column = self.get_product().get_unique_column()
        self.get_user().get_dataset().drop_duplicates(
            subset=user_unique_column,
            inplace=True
        )
        self.get_product().get_dataset().drop_duplicates(
            subset=product_unique_column,
            inplace=True
        )

    def rename_reas_input_cols(self):
        """
        Rename the column names present in reas input data to reas algorithm input column names.
        Update the unique column attributes to new column names
        """
        self.__preprocess_input_data()
        user_unique_column = self.get_user().get_unique_column()
        product_unique_column = self.get_product().get_unique_column()

        transaction_user_column = self.get_transaction().get_user_column()
        transaction_product_column = self.get_transaction().get_product_column()
        transaction_timestamp_column = self.get_transaction().get_time_stamp_column()

        self.get_transaction().get_transaction_data().get_dataset()[transaction_timestamp_column] = pd.to_datetime(
            self.get_transaction().get_transaction_data().get_dataset()[transaction_timestamp_column])

        self.get_user().get_dataset().rename(
            columns={user_unique_column: constants.REAS_USER_ID_COLUMN},
            inplace=True
        )
        self.get_user().set_unique_column(constants.REAS_USER_ID_COLUMN)

        self.get_product().get_dataset().rename(
            columns={product_unique_column: constants.REAS_PRODUCT_ID_COLUMN},
            inplace=True
        )
        self.get_product().set_unique_column(constants.REAS_PRODUCT_ID_COLUMN)

        self.get_transaction().get_transaction_data().get_dataset().rename(
            columns={
                transaction_user_column: constants.REAS_USER_ID_COLUMN,
                transaction_product_column: constants.REAS_PRODUCT_ID_COLUMN,
                transaction_timestamp_column: constants.REAS_TRANSACTION_DATE_COLUMN
            },
            inplace=True
        )
        self.get_transaction().set_user_column(constants.REAS_USER_ID_COLUMN)
        self.get_transaction().set_product_column(constants.REAS_PRODUCT_ID_COLUMN)
        self.get_transaction().set_time_stamp_column(constants.REAS_TRANSACTION_DATE_COLUMN)

        try:
            processed_user_dataset = self.__preprocess_user_df()
            self.get_user().set_dataset(processed_user_dataset)
            processed_product_dataset = self.__preprocess_product_df()
            self.get_product().set_dataset(processed_product_dataset)
        except Exception as e:
            logging.exception(f"exception in preprocessing input dataset - {e}")

        return self

    def __preprocess_user_df(self):
        user_df = self.get_user().get_dataset()
        # Step 1: Remove 'reas_user_id' column temporarily
        user_id_column = user_df.pop(constants.REAS_USER_ID_COLUMN)

        shape_before_processing = user_df.shape
        columns_before_processing = user_df.columns.tolist()

        # Step 2: Drop columns with more than 50% missing values (except user_id)
        threshold = len(user_df) * 0.5
        user_df = user_df.dropna(thresh=threshold, axis=1)

        # Step 3: Drop columns where all values are unique (excluding NaN values)
        # Explanation: Drop columns where number of unique values (excluding NaNs) equals the number of non-null rows
        unique_threshold = 0.95
        cols_to_drop = [col for col in user_df.columns if
                        user_df[col].nunique(dropna=True) / len(user_df[col].dropna()) >= unique_threshold]
        user_df.drop(columns=cols_to_drop, inplace=True)

        # Step 4: Drop columns where all values are the same (except user_id)
        # Explanation: Check if all values are the same across all rows
        user_df = user_df.loc[:, ((user_df != user_df.iloc[0]).any())]

        user_df = user_df.iloc[:, :constants.USER_COLUMN_COUNT]

        # Step 5: Add back the 'reas_user_id' column
        user_df[constants.REAS_USER_ID_COLUMN] = user_id_column

        # Final output
        logging.info(f"user df shape before preprocessing - {shape_before_processing}\n {columns_before_processing}\nuser df shape after preprocessing {user_df.shape}\n {user_df.columns.tolist()}")
        return user_df

    def __preprocess_product_df(self):
        product_df = self.get_product().get_dataset()
        product_id_column = product_df.pop(constants.REAS_PRODUCT_ID_COLUMN)
        shape_before_processing = product_df.shape
        columns_before_processing = product_df.columns.tolist()
        threshold = len(product_df) * 0.5
        product_df = product_df.dropna(thresh=threshold, axis=1)
        unique_threshold = 0.95
        cols_to_drop = [col for col in product_df.columns if
                        product_df[col].nunique(dropna=True) / len(product_df[col].dropna()) >= unique_threshold]
        product_df.drop(columns=cols_to_drop, inplace=True)
        product_df = product_df.loc[:, ((product_df != product_df.iloc[0]).any())]
        product_df = product_df.iloc[:, :constants.USER_COLUMN_COUNT]
        product_df[constants.REAS_PRODUCT_ID_COLUMN] = product_id_column
        logging.info(f"product_df shape before preprocessing - {shape_before_processing}\n {columns_before_processing}\nproduct_df shape after preprocessing {product_df.shape}\n {product_df.columns.tolist()}")
        return product_df

    def get_dataset_info(self, reas_input: Input):
        userdata = reas_input.get_user().get_dataset()
        product_data = reas_input.get_product().get_dataset()
        transaction_data = reas_input.get_transaction().get_transaction_data().get_dataset()
        self.convert_transaction_date_column(transaction_data)
        try:

            user_product_counts = transaction_data.groupby(constants.REAS_USER_ID_COLUMN)[
                constants.REAS_PRODUCT_ID_COLUMN].nunique()

            # Convert the series to a list of dictionaries
            user_product_counts_list = user_product_counts.reset_index().rename(
                columns={constants.REAS_PRODUCT_ID_COLUMN: constants.PURCHASE_COUNTS}).to_dict(orient='records')
            user_product_counts_list = sorted(user_product_counts_list, key=lambda x: x[constants.PURCHASE_COUNTS])
            user_single_product_counts = len([d for d in user_product_counts_list if d[constants.PURCHASE_COUNTS] == 1])
            user_multi_product_counts = len([d for d in user_product_counts_list if d[constants.PURCHASE_COUNTS] > 1])
            user_df_num_cols = userdata.shape[1]
            product_df_num_cols = product_data.shape[1]
            transaction_df_num_cols = transaction_data.shape[1]

            return {
                constants.USER_COUNT: len(userdata),
                constants.PRODUCT_COUNT: len(product_data),
                constants.TRANSACTION_COUNT: len(transaction_data),
                constants.PURCHASING_USERS_COUNT: len(user_product_counts_list),
                constants.SINGLE_PURCHASE_USERS_COUNT: user_single_product_counts,
                constants.MULTI_PURCHASE_USERS_COUNT: user_multi_product_counts,
                constants.USER_DF_NUM_COLUMNS: user_df_num_cols,
                constants.PRODUCT_DF_NUM_COLUMNS: product_df_num_cols,
                constants.TRANSACTION_DF_NUM_COLUMNS: transaction_df_num_cols
            }
        except Exception as e:
            logging.exception(f"InputProcessor: get_dataset_info : exception in preprocessing - {e}")
            return {'error': 'Could not fetch data info'}

    def convert_transaction_date_column(self, transaction_data):
        transaction_data[constants.REAS_TRANSACTION_DATE_COLUMN] = transaction_data[
            constants.REAS_TRANSACTION_DATE_COLUMN].dt.tz_localize(None)


def convert_tuple_to_dataframe(data_tuple):
    """
    Convert a tuple of recommendations to a DataFrame.

    Args:
    - data_tuple: Tuple of (user, recommended_items).

    Returns:
    - recommendation_df: DataFrame with user IDs and recommended product lists.
    """
    data_dict = dict(data_tuple)
    user_list = []
    products_list = []

    for user, products in data_dict.items():
        user_list.append(user)
        products_list.append(list(products))

    df = pd.DataFrame(
        {constants.REAS_USER_ID_COLUMN: user_list, constants.REAS_RECOMMENDED_PRODUCT_LIST: products_list})
    return df


def set_output_dict(
        category_type: str,
        train_user_df: pd.DataFrame,
        train_df: pd.DataFrame,
        train_product_df: pd.DataFrame,
        test_df: pd.DataFrame,
) -> dict:
    """
    Assembles output dictionary with split data information.

    """
    return {
        constants.RECOMMENDATION_TYPE: category_type,
        constants.SPLIT_INFO: {
            constants.TRAIN_SPLIT: {
                constants.USER_SPLIT: train_user_df,
                constants.TRANSACTION_SPLIT: train_df,
                constants.PRODUCT_SPLIT: train_product_df
            },
            constants.TEST_SPLIT: {
                constants.TRANSACTION_SPLIT: test_df,
            }
        }
    }


def create_evaluation_input(splitted_input: SplittedInput, prediction_output, category):
    actual_product_ids, predicted_product_ids, length_of_products = None, None, None

    if category == Recommendation_Feature.FIRST_BUY.name:
        actual_product_ids = list(splitted_input.first_buy.test_split.transaction_data[
                                      constants.REAS_PRODUCT_ID_COLUMN])
        try:
            predicted_product_ids = list(prediction_output[constants.REAS_RECOMMENDED_PRODUCT_LIST])
        except Exception as e:
            logging.exception(f"Exception in FIRST_BUY create_evaluation_input: exception - {e} ")
            predicted_product_ids = []
        length_of_products = len(splitted_input.first_buy.train_split.product_data)

    elif category == Recommendation_Feature.NEXT_BUY.name:
        actual_product_ids = splitted_input.next_buy.test_split.transaction_data[
            constants.REAS_PRODUCT_ID_COLUMN]
        try:
            if isinstance(prediction_output, list):
                predicted_product_ids = prediction_output
            else:
                predicted_product_ids = prediction_output[constants.REAS_RECOMMENDED_PRODUCT_LIST]
        except Exception as e:
            logging.exception(f"Exception in NEXT_BUY create_evaluation_input: exception - {e} ")
            predicted_product_ids = prediction_output
        length_of_products = len(splitted_input.next_buy.train_split.product_data)

    elif category == Recommendation_Feature.FREQUENT_BUY.name:
        actual_product_ids = splitted_input.frequently_bought_together.test_split.transaction_data[
            constants.REAS_PRODUCT_ID_COLUMN]
        predicted_product_ids = prediction_output
        length_of_products = len(splitted_input.frequently_bought_together.train_split.product_data)

    elif category == Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
        actual_product_ids = splitted_input.customer_who_bought_also_bought.test_split.transaction_data[
            constants.REAS_PRODUCT_ID_COLUMN]
        predicted_product_ids = prediction_output
        length_of_products = len(splitted_input.customer_who_bought_also_bought.train_split.product_data)

    return actual_product_ids, predicted_product_ids, length_of_products


def create_prediction_input(splitted_input: SplittedInput, category: str):
    reas_prediction_input = PredictionInput()

    if category == Recommendation_Feature.FIRST_BUY.name:
        user_ids = list(
            splitted_input.first_buy.test_split.transaction_data[constants.REAS_USER_ID_COLUMN])
        reas_prediction_input.set_user_id(user_ids)

        user_data = splitted_input.first_buy.train_split.user_data
        filtered_df = user_data[user_data[constants.REAS_USER_ID_COLUMN].isin(user_ids)]
        user_features = filtered_df.drop(columns=[constants.REAS_USER_ID_COLUMN]).to_dict(orient='records')
        reas_prediction_input.set_user_features(user_features)

    elif category == Recommendation_Feature.NEXT_BUY.name:
        user_ids = list(
            splitted_input.next_buy.test_split.transaction_data[constants.REAS_USER_ID_COLUMN])
        reas_prediction_input.set_user_id(user_ids)

        user_features = splitted_input.next_buy.train_split.user_data.drop(
            columns=[constants.REAS_USER_ID_COLUMN])
        user_features = user_features.to_dict(orient='records')
        reas_prediction_input.set_user_features(user_features)

        purchase_sequence = list(
            splitted_input.next_buy.test_split.transaction_data[constants.PREDICTION_INPUT_SEQUENCE])
        reas_prediction_input.set_purchase_sequence(purchase_sequence)

    elif category == Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
        user_ids = list(
            splitted_input.customer_who_bought_also_bought.test_split.transaction_data[
                constants.REAS_USER_ID_COLUMN])
        reas_prediction_input.set_user_id(user_ids)

        last_buy_ids = list(
            splitted_input.customer_who_bought_also_bought.test_split.transaction_data[
                constants.PREDICTION_INPUT])
        reas_prediction_input.set_last_buy_id(last_buy_ids)

    elif category == Recommendation_Feature.FREQUENT_BUY.name:
        user_ids = list(
            splitted_input.frequently_bought_together.test_split.transaction_data[
                constants.REAS_USER_ID_COLUMN])
        reas_prediction_input.set_user_id(user_ids)

        last_buy_ids = list(
            splitted_input.frequently_bought_together.test_split.transaction_data[
                constants.PREDICTION_INPUT])
        reas_prediction_input.set_last_buy_id(last_buy_ids)

    return reas_prediction_input

import logging
import math
from typing import List, Union, Tuple
import warnings

import numpy as np
import pandas as pd
from math import ceil
from scipy.stats import variation
from datetime import date, datetime, timedelta

import sys
import os
# print("HIII")
# print(sys.path)
# print(os.path.abspath("./reas_new"))
sys.path.insert(0, os.path.abspath("/Users/har-pt7713/Documents/PurchaseAnalytics/"))

from reas_new.core.utils import constants
from reas_new.core.utils.converter import InputProcessor

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None


class RecurrenceFinder:
    """Custom class for analyzing recurrence in customer transactional data.

    Attributes:
        USER_ID_COLUMN (str): Name of the column containing user IDs.
        PRODUCT_ID_COLUMN (str): Name of the column containing product IDs.
        TIMESTAMP_COLUMN (str): Name of the column containing timestamps.
        result (pd.DataFrame): DataFrame to store the analysis results.
    """

    def __init__(self):
        """
        Initialize the LightRepeat class.

        Args:
            USER_ID_COLUMN (str): Name of the column containing user IDs.
            PRODUCT_ID_COLUMN (str): Name of the column containing product IDs.
            TIMESTAMP_COLUMN (str): Name of the column containing timestamps.
        """
        self.repeat_df: Union[None, pd.DataFrame] = None
        self.USER_ID_COLUMN: str = constants.REAS_USER_ID_COLUMN
        self.PRODUCT_ID_COLUMN: str = constants.REAS_PRODUCT_ID_COLUMN
        self.TIMESTAMP_COLUMN: str = constants.REAS_TRANSACTION_DATE_COLUMN
        self.result: Union[None, pd.DataFrame] = None
        self.flag = 0

    def train(self, processed_input: InputProcessor):
        repeat_data = processed_input.get_transaction().get_transaction_data().get_dataset()
        # repeat_data["reas_time_stamp"] = pd.to_datetime(repeat_data["reas_time_stamp"])
        self.fit(repeat_data)
        return self

    def fit(self, repeat_data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate rebuy recommendations based on the input DataFrame.

        Args:
            repeat_data (pd.DataFrame): Input DataFrame.

        Returns:
            pd.DataFrame: DataFrame with rebuy recommendations.
        """
        if self.__validate_input_df(repeat_data):
            try:
                if self.repeat_df is None:
                    self.repeat_df = repeat_data
                logging.info("REAS :: RebuyRecommendation Logger :: RE_BUY : Model Training started and Length of InputDF :" + str(len(repeat_data)))

                repeat_days_result = repeat_data.copy()
                repeat_days_result[self.TIMESTAMP_COLUMN] = repeat_days_result[self.TIMESTAMP_COLUMN].apply(
                    lambda x: self.__convert_to_date_only(x))
                repeat_days_result = repeat_days_result.groupby(by=[self.USER_ID_COLUMN, self.PRODUCT_ID_COLUMN])[
                    self.TIMESTAMP_COLUMN].apply(list).reset_index(name=self.TIMESTAMP_COLUMN)
                repeat_days_result = repeat_days_result[
                    repeat_days_result[self.TIMESTAMP_COLUMN].apply(lambda x: len(x) > 2)]
                if repeat_days_result.empty or repeat_days_result is None:
                    if self.result is None:
                        self.result = repeat_days_result
                    return pd.DataFrame()
                repeat_days_result[self.TIMESTAMP_COLUMN] = repeat_days_result[self.TIMESTAMP_COLUMN].apply(
                    lambda x: self.__find_repeat(x))
                repeat_days_result.rename(columns={self.PRODUCT_ID_COLUMN: constants.REAS_PRODUCT_ID_COLUMN,
                                                   self.TIMESTAMP_COLUMN: constants.NEXT_BUY_TIME},
                                          inplace=True)
                repeat_days_result.dropna(inplace=True)
                if repeat_days_result.empty:
                    repeat_days_result = pd.DataFrame()
                repeat_days_result.dropna(inplace=True)
                new_columns = repeat_days_result[constants.NEXT_BUY_TIME].apply(self.__split_list)
                final_result = pd.concat([repeat_days_result, new_columns], axis=1)
                final_result.drop(constants.NEXT_BUY_TIME, axis=1, inplace=True)
                final_result.rename(
                    columns={0: constants.NEXT_BUY_TIME,
                             1: constants.REBUY_STATIC_KEY, 2: constants.REBUY_DYNAMIC_KEY, 3: constants.COUNT,
                             4: constants.REBUY_HOW_LONG_COLUMN},
                    inplace=True)
                final_result = final_result.sort_values(by=[constants.NEXT_BUY_TIME])
                return_result = final_result
                final_result[constants.NEXT_BUY_TIME] = pd.to_datetime(final_result[constants.NEXT_BUY_TIME]).apply(
                    lambda x: int(datetime.timestamp(x) * 1000))
                final_result = final_result.groupby(by=[constants.REAS_USER_ID_COLUMN]).agg({
                    constants.REAS_PRODUCT_ID_COLUMN: list,
                    constants.NEXT_BUY_TIME: list,
                    constants.REBUY_STATIC_KEY: list,
                    constants.REBUY_DYNAMIC_KEY: list,
                    constants.COUNT: list,
                    constants.REBUY_HOW_LONG_COLUMN: list
                }).reset_index()
                if self.result is None:
                    self.result = final_result
                    logging.info(f"REAS :: RebuyRecommendation LOGGER :: Model training Completed with Repeat Results Count :: {len(return_result)}")
                    len(final_result)
                return return_result
            except Exception as e:
                raise Exception(f"Error occurred during model fitting: {e}")

    def predict(self, prediction_input) -> Union[pd.DataFrame, None]:

        """
        Get the next date based on the user IDs from the self.result DataFrame.

        Args:
            user_list (List[Any]): List of user IDs.

        Returns:
            Union[pd.DataFrame]: DataFrame with nextBuyTime for the given user IDs.
        """
        if not isinstance(prediction_input, list):
            if prediction_input is not None:
                prediction_input = prediction_input.get_user_id()
        if self.result is None or self.result.empty:
            raise ValueError("This dataset doesn't consist of repeat purchases")

        if self.USER_ID_COLUMN in self.result.columns and constants.NEXT_BUY_TIME in self.result.columns:
            prediction_input_users = list(
                set(prediction_input).intersection(set(self.result[self.USER_ID_COLUMN].tolist())))
            result = self.result[self.result[self.USER_ID_COLUMN].isin(prediction_input_users)]
            return result
        else:
            raise ValueError("Required Columns are not present in the Training Result")

    def get_evaluation_metrics(self) -> dict:
        """
        Compute evaluation metrics based on the event history data.

        Returns:
            dict: Dictionary containing computed evaluation metrics.
        """
        if self.result is not None:
            event_history = self.repeat_df
            event_history[constants.EVENT_COLUMN] = event_history[self.USER_ID_COLUMN].astype(str) + event_history[
                self.PRODUCT_ID_COLUMN].astype(str)
            train, test = self.__split_train_test(event_history)
            if test.empty:
                mean_absolute_difference, mean_squared_error = None, None
            else:
                predicted_df = self.fit(train)
                predicted_df = predicted_df[
                    [constants.REAS_USER_ID_COLUMN, constants.REAS_PRODUCT_ID_COLUMN, constants.NEXT_BUY_TIME]]
                predicted_df[constants.EVENT_COLUMN] = predicted_df[self.USER_ID_COLUMN].astype(str) + predicted_df[
                    self.PRODUCT_ID_COLUMN].astype(str)
                mean_absolute_difference, mean_squared_error = self.__compute_mean_stats(test, predicted_df)

            evaluation_metrics = {constants.RECURRENCE_RATE: self.__get_recurrence_rate(),
                                  constants.MAE: mean_absolute_difference,
                                  constants.MSE: mean_squared_error}

            return evaluation_metrics
        else:
            raise ValueError("The dataset doesn't contain enough recurring events")

    def __validate_input_df(self, df: pd.DataFrame) -> bool:
        """
        Validate the input DataFrame for training.

        Parameters:
        - df (pd.DataFrame): Input DataFrame with columns specified during initialization.

        Returns:
        - bool: True if the DataFrame is valid, False otherwise.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Repeat data is empty.")

        required_columns = [self.USER_ID_COLUMN, self.PRODUCT_ID_COLUMN, self.TIMESTAMP_COLUMN]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        for col in required_columns:
            if df[col].isnull().any():
                raise ValueError(f"Column '{col}' should not contain null values")

        if len(df) < 2:
            raise ValueError("Input DataFrame must have at least two rows for analysis.")

        return True

    def __find_1d_clusters(self, points: List[float]) -> List[List[float]]:
        """
        Find clusters in a list of data points.

        Args:
            points (List[float]): List of data points.

        Returns:
            List[List[float]]: List of clusters found in the data.
        """
        clusters = []
        epsilon = ceil(
            min(points) * 0.1)  # This is the maximum distance between two data points for one to be considered as in the neighborhood of the other. Since the minimum point is relative w.r.t to data, we arbitrarily consider the epsilon to be 10 percent of the minimum value of the data.
        points_sorted = sorted(points)
        current_point = points_sorted[0]
        current_cluster = [current_point]
        for point in points_sorted[1:]:
            if point <= current_point + epsilon:
                current_cluster.append(point)
            else:
                clusters.append(current_cluster)
                current_cluster = [point]
            current_point = point
        clusters.append(current_cluster)
        return clusters

    def __is_sequence(self, points: list) -> int:
        """
        Check if a list of intervals follows a sequence pattern.

        Args:
            points (list): List of interval durations.

        Returns:
            int: 1 if the sequence follows the pattern, 0 otherwise.


        Sequence Event Occurrence Logic:

        1. List of Intervals represent a cycle
        2. The sequential event happens if intervals have a repeating cycle of duration.
        3. At least two intervals are required to form a cycle of sequential events.
        4. Each interval must occur with the same regular frequency across the cycle. In order to smoothen the checking, coefficient of variation threshold is checked instead of hard verification.

        In summary, for the event to occur, you need a repeating cycle of intervals with consistent frequency.
        """
        count_of_cycle_components = []
        clusters = self.__find_1d_clusters(points)
        flag = False
        if len(clusters) >= 2:
            for cluster in clusters:
                if len(cluster) >= 2:
                    flag = True
                else:
                    flag = False
        if flag:
            for cluster in clusters:
                count_of_cycle_components.append(len(cluster))
            if variation(count_of_cycle_components, axis=0) < constants.CO_EFFICIENT_OF_VARIATION_THRESHOLD:
                return 1
            else:
                return 0
        else:
            return -1

    def __get_interval_list(self, timestamp_list: List[datetime]) -> List[int]:
        """
        Calculate intervals between a list of timestamps.

        Args:
            timestamp_list (List[datetime]): List of timestamps.

        Returns:
            List[int]: List of interval durations.
        """
        intervalList = []
        for i in range(len(timestamp_list) - 1):
            intervalList.append(abs(timestamp_list[i].date() - timestamp_list[i + 1].date()).days)
        return intervalList

    def __sequential_purchase(self, timestamp_list: List[datetime]) -> List:
        """
        Make a recommendation for sequential purchases.

        Args:
            timestamp_list (List[datetime]): List of timestamps.

        Returns:
            date: Recommendation date for the next occurrence.
        """
        intervalList = self.__get_interval_list(timestamp_list)
        last_date = date(timestamp_list[-1].year, timestamp_list[-1].month, timestamp_list[-1].day)
        cyclePeriod = self.__find_period(intervalList)
        if cyclePeriod == 0:
            return np.NAN
        nextInterval = self.__process_next_interval_days(intervalList, cyclePeriod)
        if nextInterval != 0:
            nextDate = last_date + timedelta(days=nextInterval)
            howlong = int(datetime(timestamp_list[0].year, timestamp_list[0].month, timestamp_list[0].day, 0, 0,
                                   0).timestamp()) * 1000
            return [nextDate, constants.REBUY_STATIC_KEY_FORMAT + "19",
                    str(intervalList[:cyclePeriod]) + constants.REBUY_NUMBER_KEY, len(timestamp_list),
                    howlong]

    def __find_period(self, timeseries: List[int]) -> int:
        """
        Find the period of a repeating pattern in a list of intervals.

        Args:
            timeseries (List[int]): List of interval durations.

        Returns:
            int: The period of the repeating pattern.
        """
        autoCorrMap = {}
        min_key = 0
        for periodIndex in range(1, ((len(timeseries) // 2) + 1)):
            diff = 0
            i = 0
            for j in range(periodIndex, len(timeseries)):
                diff += math.pow((timeseries[j] - timeseries[i]), 2)
                i += 1
            diff = math.sqrt(diff)
            autoCorrMap[periodIndex] = diff
            if diff == 0:
                break
        min_value = autoCorrMap[list(autoCorrMap.keys())[0]]
        for key, value in autoCorrMap.items():
            if value < min_value:
                min_value = value
                min_key = key
        return min_key

    def __process_next_interval_days(self, interval: List[int], period: int) -> float:
        """
        Calculate the next interval in a list of intervals.

        Args:
            interval (List[int]): List of intervals.
            period (int): The period of the repeating pattern.

        Returns:
            float: The next interval duration.
        """
        end_index = len(interval) % period
        values = []
        for i in interval[end_index::period]:
            values.append(i)
        return sum(values) / len(values)

    def __perfect_pattern(self, timestamp_list: List[datetime], interval_list: List[int], random=False) -> List:
        """
        Make a recommendation for perfect patterns.

        Args:
            timestamp_list (List[datetime]): List of timestamps.
            interval_list (List[int]): List of interval durations.

        Returns:
            date: Recommendation date for the next occurrence.
        """
        if random and len(timestamp_list) > 3:
            mean_interval = ceil(sum(interval_list[-3:]) / 3)
        else:
            mean_interval = int(ceil(sum(interval_list) / len(interval_list)))
        last_date = date(timestamp_list[-1].year, timestamp_list[-1].month, timestamp_list[-1].day)
        nextDate = last_date + timedelta(days=mean_interval)
        # rebuyTime = int(datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp()) * 1000
        howlong = int(datetime(timestamp_list[0].year, timestamp_list[0].month, timestamp_list[0].day, 0, 0,
                               0).timestamp()) * 1000
        return [nextDate, constants.REBUY_STATIC_KEY_FORMAT + "9", str(mean_interval) + constants.REBUY_NUMBER_KEY,
                len(timestamp_list), howlong]

    def __find_repeat(self, timestamp_list: List[datetime]) -> List:
        """
        Find and make a recommendation for repeating patterns in a list of intervals.

        Args:
            timestamp_list (List[datetime]): List of timestamps.

        Returns:
            Union[date, np.nan]: Recommendation date for the next occurrence or np.nan if not applicable.
        """
        if timestamp_list != [] and timestamp_list is not None and len(timestamp_list) >= 2:
            timestamp_list.sort()
            interval_list = self.__get_interval_list(timestamp_list)
            if len(interval_list) >= 4:
                if self.__is_sequence(interval_list) == 1 or self.__is_sequence(interval_list) == 0:
                    return self.__sequential_purchase(timestamp_list)
            if variation(interval_list, axis=0) <= constants.CO_EFFICIENT_OF_VARIATION_THRESHOLD:
                return self.__perfect_pattern(timestamp_list, interval_list)
            else:
                return self.__perfect_pattern(timestamp_list, interval_list, random=True)
        else:
            return np.NAN

    def __convert_to_date_only(self, time: datetime) -> date:
        """
        Convert a datetime object to date.

        Args:
            time (datetime): Datetime object.

        Returns:
            date: Date without time.
        """
        date_without_time = datetime(time.year, time.month, time.day)
        return date_without_time

    @staticmethod
    def __split_list(row: List[Union[str, date]]) -> pd.Series:
        """
        Split a row into separate columns.

        Args:
            row (List[Union[str, date]]): List of values.

        Returns:
            pd.Series: Series with separate values.
        """
        return pd.Series(row)

    def __get_recurrence_rate(self) -> float:
        """
        Calculate the recurrence rate of events.

        Returns:
            float: Average frequency of events.
        """

        events_recurrence = self.repeat_df
        event_counts = events_recurrence[constants.EVENT_COLUMN].value_counts()
        average_frequency = event_counts.mean()

        return average_frequency

    def __compute_mean_stats(self, test_df: pd.DataFrame, predicted_df: pd.DataFrame) -> Tuple[float, float]:
        """
        Compute mean statistics of date differences based on test and predicted DataFrames.

        Args:
            test_df (pd.DataFrame): DataFrame containing test data.
            predicted_df (pd.DataFrame): DataFrame containing predicted data.

        Returns:
            Tuple[float, float]: Mean date difference and mean squared date difference.
        """

        merged_df = pd.merge(test_df, predicted_df, on=constants.EVENT_COLUMN)

        merged_df[constants.DATE_TEST] = pd.to_datetime(
            merged_df[self.TIMESTAMP_COLUMN])
        merged_df[constants.DATE_PREDICTED] = pd.to_datetime(
            merged_df[constants.NEXT_BUY_TIME], unit='ms')

        merged_df[constants.DATE_DIFFERENCE] = abs(
            (merged_df[constants.DATE_PREDICTED] - merged_df[
                constants.DATE_TEST]).dt.days)
        merged_df[constants.SQUARED_DATE_DIFFERENCE] = (merged_df[
                                                            constants.DATE_PREDICTED] -
                                                        merged_df[
                                                            constants.DATE_TEST]).dt.days ** 2

        mean_date_difference = merged_df[constants.DATE_DIFFERENCE].mean()
        mean_squared_date_difference = merged_df[constants.SQUARED_DATE_DIFFERENCE].mean()

        return mean_date_difference, mean_squared_date_difference

    def __split_train_test(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split the DataFrame into train and test sets.

        Args:
            df (pd.DataFrame): Input DataFrame.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Train and test DataFrames.
        """
        event_counts = df[constants.EVENT_COLUMN].value_counts()
        repeated_events = event_counts[event_counts > 3].index.tolist()

        train = df[~((df[constants.EVENT_COLUMN].isin(repeated_events)) &
                     (df.groupby(constants.EVENT_COLUMN).cumcount(ascending=False) == 0))]

        test = df[df[constants.EVENT_COLUMN].isin(repeated_events)].groupby(
            constants.EVENT_COLUMN).tail(1)

        train[self.TIMESTAMP_COLUMN] = pd.to_datetime(
            train[self.TIMESTAMP_COLUMN],
            unit=constants.MILLIE_SECONDS)
        test[self.TIMESTAMP_COLUMN] = pd.to_datetime(
            test[self.TIMESTAMP_COLUMN],
            unit=constants.MILLIE_SECONDS)

        return train, test

#

l = [["ega", "iphone", "2023-04-01"], ["ega", "iphone", "2023-04-3"], ["ega", "iphone", "2023-04-09"],
     ["ega", "iphone", "2023-04-11"], ["ega", "iphone", "2023-04-17"], ["ega", "iphone", "2023-04-19"],
     ["ega", "iphone", "2023-04-25"], ["ega", "iphone", "2023-04-27 "],
     ["ega", "iphone1", "2023-04-01"],
     ["ega", "iphone1", "2023-04-3"],
     ["ega", "iphone1", "2023-04-05"],
     ["ega", "iphone1", "2023-04-7"], ["ega", "iphone1", "2023-04-9"],
     ["ega", "iphone12", "2023-04-01"], ["ega", "iphone12", "2023-04-3"],
     ["ega", "iphone12", "2023-04-05"],
     ["ega", "iphone12", "2023-04-7"], ["ega", "iphone12", "2023-04-9"]]
inputDF = pd.DataFrame(l, columns=["USERCOLUMN", "PRODUCTCOLUMN", "CLOSINGDATE"])
inputDF["CLOSINGDATE"] = pd.to_datetime(inputDF["CLOSINGDATE"],format="mixed")
inputDF.rename(columns={"USERCOLUMN": constants.REAS_USER_ID_COLUMN, "PRODUCTCOLUMN": constants.REAS_PRODUCT_ID_COLUMN,
                        "CLOSINGDATE": constants.REAS_TRANSACTION_DATE_COLUMN}, inplace=True)
r = RecurrenceFinder()
r.fit(repeat_data=inputDF)
print(r.result)
# print(r.get_evaluation_metrics())

# transaction_dataset = pd.read_csv(
#     '/Users/egappan-13795/Desktop/WD/CrmIntelligencePy/NumericAnalytics/src/PurchaseAnalytics/transaction_1.csv')
# transaction_dataset = transaction_dataset.rename(
#     columns={"accountid": constants.REAS_USER_ID_COLUMN, "potentialcf111": constants.REAS_PRODUCT_ID_COLUMN,
#              "closingdate": constants.REAS_TRANSACTION_DATE_COLUMN})
# transaction_dataset[constants.REAS_TRANSACTION_DATE_COLUMN] = pd.to_datetime(
#     transaction_dataset[constants.REAS_TRANSACTION_DATE_COLUMN])
# # print(transaction_dataset)
# r = RecurrenceFinder()
# r.fit(repeat_data=transaction_dataset)
# print(r.result)
# print(r.get_evaluation_metrics())

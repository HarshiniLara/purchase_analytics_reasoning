import math
import time
import traceback
import numpy as np
import pandas as pd
from math import ceil
import logging as log
from scipy.stats import variation
from datetime import date, datetime, timedelta
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat import Light_Repeat_Constants
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat.rebuy_hourly import \
    repeat_hourly

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)


class LightRepeat:
    """Class for analyzing Repetitions in Activity logs data."""

    def find_1d_clusters(self, points: list) -> list:

        """
            Find clusters in a list of data points.

            Args:
                points (list): List of data points.

            Returns:
                list: List of clusters found in the data.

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

    def is_sequence(self, points: list) -> int:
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
        clusters = self.find_1d_clusters(points)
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
            if variation(count_of_cycle_components, axis=0) < Light_Repeat_Constants.COEFFECIENT_OF_VARIATION_THRESHOLD:
                return 1
            else:
                return 0
        else:
            return -1

    def getIntervalList(self, timestampList: list) -> list:
        """
            Calculate intervals between a list of timestamps.

            Args:
                timestampList (list): List of timestamps.

            Returns:
                list: List of interval durations.

        """
        intervalList = []
        for i in range(len(timestampList) - 1):
            intervalList.append(abs(timestampList[i].date() - timestampList[i + 1].date()).days)
        return intervalList

    def sequentialPurchase(self, timestampList: list) -> int:
        """
            Make a recommendation for sequential purchases.

            Args:
                timestampList (list): List of timestamps.

            Returns:
                Datetime : Recommendation datetime for next occurrence.

        """
        intervalList = self.getIntervalList(timestampList)
        last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
        cyclePeriod = self.findPeriod(intervalList)
        if cyclePeriod == 0:
            return np.NAN
        nextInterval = self.processNextInterval_days(intervalList, cyclePeriod)
        if nextInterval != 0:
            nextDate = last_date + timedelta(days=nextInterval)
            rebuyTime = int(datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp()) * 1000
            return rebuyTime
        else:
            return np.NAN

    def findPeriod(self, timeseries: list) -> int:
        """
            Find the period of a repeating pattern in a list of intervals.

            Args:
                timeseries (list): List of interval durations.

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

    def processNextInterval_days(self, interval: list, period: int) -> float:
        """
            Calculate the next interval in a list of intervals.

            Args:
                interval (list): List of intervals.
                period (int): The period of the repeating pattern.

            Returns:
                float: The next interval duration.

        """
        end_index = len(interval) % period
        values = []
        for i in interval[end_index::period]:
            values.append(i)
        try:
            result = sum(values) / len(values)
        except ZeroDivisionError:
            result = 0

        return result

    def perfectPattern(self, timestamp_list: list, interval_list: list) -> float:
        """
            Make a recommendation for perfect patterns.

            Args:
                timestamp_list (list): List of timestamps.
                interval_list (list): List of interval durations.

            Returns:
                 Datetime : Recommendation datetime for next occurrence.

        """
        mean_interval = ceil(sum(interval_list) / len(interval_list))
        last_date = date(timestamp_list[-1].year, timestamp_list[-1].month, timestamp_list[-1].day)
        nextDate = last_date + timedelta(days=mean_interval)
        nextDate = datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp() * 1000
        return nextDate

    def find_repeat(self, timestamp_list: list) -> float:
        """
            Find and make a recommendation for repeating patterns in a list of intervals.

            Args:
                timestamp_list (list): List of timestamps.

            Returns:
                Datetime : Recommendation datetime for next occurrence.

        """
        if timestamp_list != [] and timestamp_list is not None and len(timestamp_list) >= 2:
            timestamp_list.sort()
            interval_list = self.getIntervalList(timestamp_list)
            if len(interval_list) >= 4:
                if self.is_sequence(interval_list) == 1 or self.is_sequence(interval_list) == 0:
                    return self.sequentialPurchase(timestamp_list)
            if variation(interval_list, axis=0) <= Light_Repeat_Constants.COEFFECIENT_OF_VARIATION_THRESHOLD:
                return self.perfectPattern(timestamp_list, interval_list)
            else:
                if len(interval_list) > 3:
                    return self.perfectPattern(timestamp_list, interval_list[-3:])
                return self.perfectPattern(timestamp_list, interval_list)
        else:
            return np.NAN

    def convert_to_date_only(self, time: datetime) -> date:
        date_without_time = datetime(time.year, time.month, time.day)
        return date_without_time

    def split_list(self, row: list) -> pd.Series:
        """
            Split a row into separate columns.

            Args:
                row (list): List of values.

            Returns:
                pd.Series: Series with separate values.

        """
        return pd.Series(row)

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

        required_columns = [Light_Repeat_Constants.USER_ID_COLUMN, Light_Repeat_Constants.PRODUCT_ID_COLUMN, Light_Repeat_Constants.TIMESTAMP_COLUMN]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        for col in required_columns:
            if df[col].isnull().any():
                raise ValueError(f"Column '{col}' should not contain null values")

        if len(df) < 2:
            raise ValueError("Input DataFrame must have at least two unique rows for analysis.")

        return True

    def rebuyRecommendationTrain(self, repeat_df: pd.DataFrame) -> pd.DataFrame:
        """
            Generate rebuy recommendations based on the input DataFrame.

            Args:
                df (pd.DataFrame): Input DataFrame.

            Returns:
                pd.DataFrame: DataFrame with rebuy recommendations.
                :param repeat_df:

        """
        modelStartTime = time.time()
        log.info(
            f"REAS :: WORKDRIVE RebuyRecommendation LOGGER ::Model started ::started time is {modelStartTime} ")

        if repeat_df.empty or repeat_df is None:
            log.info(
                "REAS :: WORKDRIVE RebuyRecommendation Logger :: RE_BUY : " + " : <Files Activity Dataset is null or empty>")
            return pd.DataFrame()
        try:
            repeat_df.drop_duplicates(inplace=True)
            self.__validate_input_df(repeat_df)
            log.info(
                "REAS :: WORKDRIVE RebuyRecommendation Logger :: RE_BUY : Length of InputDF " + str(len(repeat_df)))
            df = repeat_df.copy()
            hourly_df = repeat_df.copy()
            df[Light_Repeat_Constants.TIMESTAMP_COLUMN] = df[Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(
                lambda x: self.convert_to_date_only(x))
            repeat_days_result = \
            df.groupby(by=[Light_Repeat_Constants.USER_ID_COLUMN, Light_Repeat_Constants.PRODUCT_ID_COLUMN])[
                Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(list).reset_index(
                name=Light_Repeat_Constants.TIMESTAMP_COLUMN)
            repeat_days_result = repeat_days_result[
                repeat_days_result[Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(lambda x: len(x) > 1)]
            if repeat_days_result.empty or repeat_days_result is None:
                log.info(
                    "REAS ::WORKDRIVE RebuyRecommendation Logger :: RE_BUY : " + " : <Preprocessed Dataset is null or empty>")
                return pd.DataFrame()
            repeat_days_result[Light_Repeat_Constants.TIMESTAMP_COLUMN] = repeat_days_result[
                Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(
                lambda x: self.find_repeat(x))
            repeat_hourly_result = repeat_hourly(hourly_df)

            final_result = pd.merge(repeat_hourly_result, repeat_days_result,
                                    on=[Light_Repeat_Constants.USER_ID_COLUMN,
                                        Light_Repeat_Constants.PRODUCT_ID_COLUMN],
                                    how="right")
            final_result.rename(columns={Light_Repeat_Constants.PRODUCT_ID_COLUMN: "product",
                                         Light_Repeat_Constants.TIMESTAMP_COLUMN: "nextBuyTime"},
                                inplace=True)
            final_result.dropna(inplace=True)
            final_result["nextBuyTime"] = final_result["nextBuyTime"].astype(int)
            modelEndTime = time.time()
            log.info(
                f"REAS :: WORKDRIVE RebuyRecommendation LOGGER :: Model :: Training Successful, Total time taken :: {modelEndTime - modelStartTime} :: Repeat Results Count :: {final_result.shape[0]}")
            return final_result
        except Exception as e:
            log.exception(f"REAS :: WORKDRIVE RebuyRecommendation :: Exception occurred while Training :: {e}")
            log.info(traceback.print_exc())
            return pd.DataFrame()




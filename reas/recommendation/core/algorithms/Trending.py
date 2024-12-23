import logging
import traceback
import pandas as pd
from math import sqrt
from datetime import datetime
from src.PurchaseAnalytics.reas.recommendation.utils import Constants


class TrendAnalyzer:
    """Class for analyzing trends in transactional data."""

    def __init__(self):
        """Initialize TrendAnalyzer class."""
        pass

    @staticmethod
    def _rolling_zscore(data: list, decay: float = 0.8) -> float:

        """
        Calculate the rolling z-score for a given dataset.

        Args:
        - data (list): List of data points for which z-score needs to be calculated.
        - decay (float): Decay factor for exponential smoothing. Defaults to 0.8.

        Returns:
        - float: Calculated z-score for the last data point.
        """

        if len(data) < 2:
            return data[0]

        point = data[-1]
        avg = float(data[0])
        squared_average = float(data[0] ** 2)

        def exponential_smoothing(point, average, sq_average):
            average = average * decay + point * (1 - decay)
            sq_average = sq_average * decay + (point ** 2) * (1 - decay)
            return average, sq_average

        def calculate_zscore(average, sq_average, value):
            std = round(sqrt(sq_average - avg ** 2))
            if std == 0:
                return value - average
            return (value - average) / std

        for points in data[:-1]:
            avg, squared_average = exponential_smoothing(points, avg, squared_average)

        z_score = calculate_zscore(avg, squared_average, point)
        return z_score

    def _trending(self, transactions_df: pd.DataFrame, date_range: list) -> list:

        """
        Calculate trending products based on transactional data.

        Args:
        - transactions_df (DataFrame): DataFrame containing transactional data.
        - last_n_days (int): Number of days for trend calculation.

        Returns:
        - list: List of trending products based on z-score.
        """

        try:
            logging.info("REAS :: ABM :: Trending :: <initiated>")
            transactions_df[Constants.TIMESTAMP_COLUMN] = pd.to_datetime(
                transactions_df[Constants.TIMESTAMP_COLUMN], unit=Constants.MILLISECONDS)
            end_date = datetime.utcfromtimestamp(int(date_range[1]) / 1000)
            start_date = datetime.utcfromtimestamp(int(date_range[0]) / 1000)
            filtered_transactions = transactions_df[
                (transactions_df[Constants.TIMESTAMP_COLUMN] >= start_date) & (
                        transactions_df[Constants.TIMESTAMP_COLUMN] <= end_date)
                ]
            if filtered_transactions.empty or len(filtered_transactions) == 0:
                return []
            sorted_transactions = filtered_transactions.sort_values(by=[Constants.TIMESTAMP_COLUMN]).reset_index(
                drop=True)

            """
            The below code segment calculates the count of transactions for each product over time. 
            It first sets all values in the PRODUCT_ID_COLUMN_COUNT column to 1. 
            Then, it groups the sorted transactions by product ID and timestamp, aggregating the counts within each day. 
            Finally, it rearranges the data to display each product's transaction count over time, grouping by product ID and providing a list of daily transaction counts.
            """
            sorted_transactions[Constants.PRODUCT_ID_COLUMN_COUNT] = [1] * len(sorted_transactions)
            transactions_by_product_time = sorted_transactions.groupby([Constants.PRODUCT_ID_COLUMN,
                                                                        pd.Grouper(key=Constants.TIMESTAMP_COLUMN,
                                                                                   freq=Constants.ONE_DAY_FREQUENCY)]).count().unstack(
                fill_value=0).stack().reset_index()

            transactions_by_product = transactions_by_product_time.groupby(Constants.PRODUCT_ID_COLUMN)[
                Constants.PRODUCT_ID_COLUMN_COUNT].apply(list).reset_index(name=Constants.PRODUCT_ID_COLUMN_COUNT_LIST)

            """ Now it calculates the rolling Z_Score for the list calculated above for each product"""

            transactions_by_product[Constants.Z_SCORE] = transactions_by_product.apply(
                lambda row: self._rolling_zscore(row[Constants.PRODUCT_ID_COLUMN_COUNT_LIST]), axis=1)

            transactions_by_product.dropna(inplace=True)

            top_trending_products = transactions_by_product.sort_values(by=[Constants.Z_SCORE],
                                                                        ascending=False).reset_index(drop=True)

            logging.info("REAS :: ABM :: Trending :: <completed>")
            return top_trending_products[Constants.PRODUCT_ID_COLUMN].tolist()

        except Exception as e:
            raise Exception(f"Exception while running Trending :: {e}")

    def __validate_data(self, data: pd.DataFrame, list_of_dates):
        if data.empty:
            raise ValueError("Empty DataFrame can't be processed.")

        if 'reas_timestamp' not in data.columns or 'reas_product_id' not in data.columns:
            raise ValueError("Invalid columns. 'reas_timestamp' and 'reas_product_id' columns are required.")

        if data['reas_timestamp'].dtype != 'int64':
            raise ValueError("Timestamp column is not in epoch milliseconds.")

        if (data['reas_timestamp'] < 10 ** 11).any():
            raise ValueError(
                "Timestamp column appears to contain values less than 10**12, indicating not epoch milliseconds.")

        for date_range in list_of_dates:
            if len(date_range) != 2:
                raise ValueError(
                    "Interval value should consist of both start date and end date")

            epoch_milliseconds_1 = int(date_range[0])
            epoch_milliseconds_2 = int(date_range[1])

            epoch_seconds_1 = epoch_milliseconds_1 / 1000
            epoch_seconds_2 = epoch_milliseconds_2 / 1000

            time_difference_seconds = epoch_seconds_2 - epoch_seconds_1

            days_difference = time_difference_seconds / (24 * 3600)
            if abs(days_difference) > 100000:
                raise ValueError(
                    "Interval value between start date and end date is too large. Please provide a smaller interval.")

    def get_trending_dict(self, transactions_df: pd.DataFrame, list_of_dates: list, n_products: int) -> dict:

        """
        Calculate trending products for multiple intervals.

        Args:
        - transactions_df (DataFrame): DataFrame containing transactional data.
        - list_of_days (list): List of time intervals (number of days).
        - n_products (int): Number of top trending products to return.

        Returns:
        - dict: Dictionary mapping intervals to lists of trending products.
        """
        try:

            self.__validate_data(transactions_df, list_of_dates)

            trending_dict = {}
            for date_range in list_of_dates:
                trending_dict[str(date_range)] = self._trending(transactions_df, date_range)[:n_products]

            response = {
                "status": "success",
                "code": 200,
                "message": "Request successful",
                "data": trending_dict
            }
            return response

        except ValueError as ve:

            return {
                "status": "error",
                "code": 400,
                "message": "Bad Request",
                "details": str(ve)
            }
        except Exception as e:
            traceback_info = traceback.format_exc()

            # Handle other unexpected exceptions
            return {
                "status": "error",
                "code": 500,
                "message": "Internal Server Error",
                "details": f"An unexpected error occurred {traceback_info.splitlines()[-2]}: {str(e)}"
            }



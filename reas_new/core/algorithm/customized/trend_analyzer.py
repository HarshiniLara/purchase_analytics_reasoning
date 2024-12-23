import logging

import numpy as np
import pandas as pd
from math import sqrt

from src.PurchaseAnalytics.reas_new.core.utils import constants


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

    def _trending(self, transactions_df: pd.DataFrame) -> pd.DataFrame:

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
            transactions_df[constants.TIMESTAMP_COLUMN] = pd.to_datetime(
                transactions_df[constants.TIMESTAMP_COLUMN], unit=constants.MILLISECONDS)
            filtered_transactions = transactions_df.copy()
            if filtered_transactions.empty or len(filtered_transactions) == 0:
                return pd.DataFrame()
            sorted_transactions = filtered_transactions.sort_values(by=[constants.TIMESTAMP_COLUMN]).reset_index(
                drop=True)

            """
            The below code segment calculates the count of transactions for each product over time. 
            It first sets all values in the PRODUCT_ID_COLUMN_COUNT column to 1. 
            Then, it groups the sorted transactions by product ID and timestamp, aggregating the counts within each day. 
            Finally, it rearranges the data to display each product's transaction count over time, grouping by product ID and providing a list of daily transaction counts.
            """
            sorted_transactions[constants.PRODUCT_ID_COLUMN_COUNT] = [1] * len(sorted_transactions)
            transactions_by_product_time = sorted_transactions.groupby([constants.REAS_PRODUCT_ID_COLUMN,
                                                                        pd.Grouper(key=constants.TIMESTAMP_COLUMN,
                                                                                   freq=constants.ONE_DAY_FREQUENCY)]).count().unstack(
                fill_value=0).stack().reset_index()

            transactions_by_product = transactions_by_product_time.groupby(constants.REAS_PRODUCT_ID_COLUMN)[
                constants.PRODUCT_ID_COLUMN_COUNT].apply(list).reset_index(name=constants.PRODUCT_ID_COLUMN_COUNT_LIST)

            """ Now it calculates the rolling Z_Score for the list calculated above for each product"""

            transactions_by_product[constants.Z_SCORE] = transactions_by_product.apply(
                lambda row: self._rolling_zscore(row[constants.PRODUCT_ID_COLUMN_COUNT_LIST]), axis=1)

            transactions_by_product.dropna(inplace=True)

            top_trending_products = transactions_by_product.sort_values(by=[constants.Z_SCORE],
                                                                        ascending=False).reset_index(drop=True)

            logging.info("REAS :: ABM :: Trending :: <completed>")

            top_trending_products['z_score_softmax'] = top_trending_products[
                constants.Z_SCORE].apply(lambda x: np.exp(x))

            softmax_denominator = sum(top_trending_products['z_score_softmax'].tolist())

            top_trending_products['Trending_Percentage'] = top_trending_products['z_score_softmax'].apply(lambda x: round(100 * (x / softmax_denominator), 2))

            return top_trending_products[[constants.REAS_PRODUCT_ID_COLUMN, 'Trending_Percentage']]

        except Exception as e:
            raise Exception(f"Exception while running Trending :: {e}")

    def __validate_data(self, data: pd.DataFrame):
        if data.empty:
            raise ValueError("Empty DataFrame can't be processed.")

        if 'reas_timestamp' not in data.columns or 'reas_product_id' not in data.columns:
            raise ValueError("Invalid columns. 'reas_timestamp' and 'reas_product_id' columns are required.")

        if data['reas_timestamp'].dtype != 'int64':
            raise ValueError("Timestamp column is not in epoch milliseconds.")

        if (data['reas_timestamp'] < 10 ** 11).any():
            raise ValueError(
                "Timestamp column appears to contain values less than 10**11, indicating not epoch milliseconds.")

    def get_trending_dict(self, transactions_df: pd.DataFrame) -> pd.DataFrame:

        """
        Calculate trending products for multiple intervals.

        Args:
        - transactions_df (DataFrame): DataFrame containing transactional data.
        - list_of_days (list): List of time intervals (number of days).
        - n_products (int): Number of top trending products to return.

        Returns:
        - dict: Dictionary mapping intervals to lists of trending products.
        """
        self.__validate_data(transactions_df)

        return self._trending(transactions_df)


if __name__ == '__main__':
    # Sample transactional data
    transaction_data = {
        'reas_timestamp': [1632950400000, 1632950400000, 1632950400000, 1633036800000, 1633036800000,
                           1633123200000, 1633123200000, 1633209600000, 1633209600000, 1633209600000],

        'reas_product_id': ['A', 'B', 'A', 'B', 'C', 'A', 'B', 'A', 'B', 'C']
    }

    # Create a DataFrame from the transactional data
    transactions_df = pd.DataFrame(transaction_data)

    # Display the DataFrame
    print(transactions_df)

    d = TrendAnalyzer()
    print(d.get_trending_dict(transactions_df=transactions_df))

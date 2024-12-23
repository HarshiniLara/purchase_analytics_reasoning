import logging
import random
import time
import numpy as np
from datetime import datetime, timedelta

import pandas as pd

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Trending import Trending_Constants


class TrendAnalyzer:
    """Class for analyzing trends in transactional data."""
    def __init__(self):
        """Initialize TrendAnalyzer class."""
        pass

    @staticmethod
    def rolling_score(data: list, decay: float = 0.7) -> float:
        """
        Calculate the rolling score for a given dataset.

        Args:
        - data (list): List of data points for which z-score needs to be calculated.
        - decay (float): Decay factor for exponential smoothing. Defaults to 0.8.

        Returns:
        - float: Calculated rolling_score for the last data point.
        """

        # if len(data) < 2:
        #     return np.nan

        rolling_score = 0

        def exponential_smoothing(point, average):
            rolling_average = average * decay + point * (1 - decay)
            return rolling_average

        for point in data:
            rolling_score = exponential_smoothing(point, rolling_score)

        return rolling_score

    @staticmethod
    def trending(transactions_df: pd.DataFrame) -> pd.DataFrame:

        """
        Calculate trending products based on transactional data.

        Args:
        - transactions_df (DataFrame): DataFrame containing transactional data.
        - last_n_days (int): Number of days for trend calculation.

        Returns:
        - list: List of trending products based on z-score.
        """

        try:
            logging.info("REAS :: WORKDRIVE :: Trending :: <initiated>")

            transactions_df[Trending_Constants.TIMESTAMP_COLUMN] = pd.to_datetime(
                transactions_df[Trending_Constants.TIMESTAMP_COLUMN], unit=Trending_Constants.MILLISECONDS)
            sorted_transactions = transactions_df.sort_values(by=[Trending_Constants.TIMESTAMP_COLUMN]).reset_index(
                drop=True)
            sorted_transactions[Trending_Constants.PRODUCT_ID_COLUMN_COUNT] = [1] * len(sorted_transactions)
            transactions_by_product_time = sorted_transactions.groupby([Trending_Constants.FILE,
                                                                        pd.Grouper(key=Trending_Constants.TIMESTAMP_COLUMN,
                                                                                   freq=Trending_Constants.ONE_SECOND_FREQUENCY)]).count().unstack(
                fill_value=0).stack().reset_index()

            transactions_by_product = transactions_by_product_time.groupby(Trending_Constants.FILE)[
                Trending_Constants.PRODUCT_ID_COLUMN_COUNT].apply(list).reset_index(name=Trending_Constants.FILE_COUNT_LIST)

            transactions_by_product[Trending_Constants.Z_SCORE] = transactions_by_product.apply(
                lambda row: TrendAnalyzer.rolling_score(row[Trending_Constants.FILE_COUNT_LIST]), axis=1)

            transactions_by_product.dropna(inplace=True)

            top_trending_products = transactions_by_product.sort_values(by=[Trending_Constants.Z_SCORE],
                                                                        ascending=False).reset_index(drop=True)

            logging.info("REAS :: WORKDRIVE :: Trending :: <completed>")
            return top_trending_products[[Trending_Constants.FILE,Trending_Constants.Z_SCORE]]

        except Exception as e:
            logging.exception(f"Exception while running Trending :: {e}")
            return pd.DataFrame()
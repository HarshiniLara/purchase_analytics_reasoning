import traceback

import pandas as pd
import logging

from src.PurchaseAnalytics.reas.recommendation_segmentation.utils import Constants

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.DEBUG,
)
"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   07/03/23

"""

class PopularProductRecommendation:

    @staticmethod
    def train(ReasInputDataset:pd.DataFrame()):
        popularRecommendationDF = pd.DataFrame()
        if ReasInputDataset.empty:
            logging.info(f"{Constants.POPULAR_PRODUCT_RECOMMENDATION_LOGGER}No rows found for given Dataset :: EmptyDF")
            popularRecommendationDF = None

        try:

            logging.info(f"{Constants.POPULAR_PRODUCT_RECOMMENDATION_LOGGER} <Model Training Initiated>")
            popularRecommendationDF = ReasInputDataset[[Constants.PRODUCT_ID_COLUMN]]
            popularRecommendationDF = popularRecommendationDF.groupby(Constants.PRODUCT_ID_COLUMN).size().reset_index(name =Constants.FREQUENCY_COLUMN)
            popularRecommendationDF = popularRecommendationDF.sort_values(by=Constants.FREQUENCY_COLUMN, ascending=False,ignore_index=True)
            # popularRecommendationDF = popularRecommendationDF.drop(columns=Constants.FREQUENCY_COLUMN, axis=1) # taking the frequency column
            # popularRecommendationDF = popularRecommendationDF.iloc[:Constants.NO_OF_POPULAR_RECOMMENDATIONS] # taking all rows

            if len(popularRecommendationDF) < Constants.NO_OF_POPULAR_RECOMMENDATIONS:
                logging.info(f"{Constants.POPULAR_PRODUCT_RECOMMENDATION_LOGGER} <Insufficient Recommendations>")

            logging.info(f"{Constants.POPULAR_PRODUCT_RECOMMENDATION_LOGGER} <Model Training Successful>")
        except Exception as e:
            logging.exception(f"{Constants.POPULAR_PRODUCT_RECOMMENDATION_LOGGER}<Training unsuccessful : Exception occurred> :: {e} ")
            logging.info(traceback.print_exc())

        return popularRecommendationDF


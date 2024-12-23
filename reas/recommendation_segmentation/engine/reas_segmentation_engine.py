import logging
import traceback

import pandas as pd

from src.PurchaseAnalytics.reas.recommendation_segmentation.core.data_preprocess import PreProcessing
from src.PurchaseAnalytics.reas.recommendation_segmentation.utils import Constants
from src.PurchaseAnalytics.reas.recommendation_segmentation.model.PopularProductRecommendation import PopularProductRecommendation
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

class RecommendationSegmentationEngine:

    @staticmethod
    def get_product_analysis_info(SegmentationInput: pd.DataFrame):

        ProductAnalysisInfo = dict()

        if SegmentationInput.empty:
            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER} No rows found in given dataset :: Empty DF")

        try:

            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<Product Information Analysis Started>")
            engine_input_df, generated_df = PreProcessing.pre_process_input(SegmentationInput)
            model_output_df = PopularProductRecommendation.train(engine_input_df)
            freq_criteria = model_output_df[Constants.FREQUENCY_COLUMN].mean()

            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<calculating Most Recommended Product :: initiated>")
            most_recommended_product_df = model_output_df[model_output_df[Constants.FREQUENCY_COLUMN] >= freq_criteria]
            MostRecommendedProductsList = most_recommended_product_df[Constants.PRODUCT_ID_COLUMN].tolist()
            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<calculating Most Recommended Product :: completed>")

            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<calculating Least Recommended Product :: initiated>")
            least_recommended_product_df = model_output_df[model_output_df[Constants.FREQUENCY_COLUMN] < freq_criteria]
            LeastRecommendedProductsList = least_recommended_product_df[Constants.PRODUCT_ID_COLUMN].tolist()
            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<calculating Least Recommended Product :: completed>")
            ProductAnalysisInfo[Constants.MOST_RECOMMENDED_PRODUCT] = MostRecommendedProductsList
            ProductAnalysisInfo[Constants.LEAST_RECOMMENDED_PRODUCT] = LeastRecommendedProductsList

            logging.info(f"{Constants.SEGMENTATION_ENGINE_LOGGER}<Product Information Analysis  Completed>")

        except Exception as e:
            logging.exception(f"{Constants.SEGMENTATION_ENGINE_LOGGER} Exception occurred while getting product analysis information :: {e}")
            logging.info(traceback.print_exc())

        return ProductAnalysisInfo

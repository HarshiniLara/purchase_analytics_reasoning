import json
import traceback
import numpy as np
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

class PreProcessing:

    @staticmethod
    def pre_process_input(segmentationInputDF:pd.DataFrame()):
        logging.info(f"{Constants.SEGMENTATION_LOGGER}<pre-processing the input initiated>")
        ReasSegmentationInputDF = pd.DataFrame()
        ReasInputDF =pd.DataFrame()
        if not segmentationInputDF.empty:
            try:
                RenamedDF = PreProcessing.rename_the_inputDF(segmentationInputDF)
                GroupedDF = RenamedDF.groupby(Constants.PRODUCT_ID_COLUMN)[Constants.SEGMENT_ID_COLUMN].apply(lambda x: np.unique(x).tolist()).reset_index()
                ReasInputDF = PreProcessing.generate_column(GroupedDF)
                ReasSegmentationInputDF = pd.merge(RenamedDF, ReasInputDF, on=Constants.PRODUCT_ID_COLUMN, how='outer')
            except Exception as e:
                logging.exception(f"{Constants.SEGMENTATION_LOGGER}Exception occurred during pre-processing the input :: {e}")
                logging.info(traceback.print_exc())


        else:
            ReasSegmentationInputDF = None
            logging.info(f"{Constants.SEGMENTATION_LOGGER}No rows found in given dataset :: EmptyDF ")
        logging.info(f"{Constants.SEGMENTATION_LOGGER}<pre-processing the input completed>")
        return ReasSegmentationInputDF,ReasInputDF


    @staticmethod
    def generate_column(segmentationDF : pd.DataFrame()):
        logging.info(f"{Constants.SEGMENTATION_LOGGER}<Generate Column Initiated>")
        try:
            segmentationDF[Constants.SEGMENT_COUNT_COLUMN] = segmentationDF[Constants.SEGMENT_ID_COLUMN].apply(lambda x: len(x))

            segmentationDF.drop(columns=[Constants.SEGMENT_ID_COLUMN],axis=1,inplace=True)
            logging.info(f"{Constants.SEGMENTATION_LOGGER} <Generate Column completed>")
        except Exception as e:
            logging.exception(f"{Constants.SEGMENTATION_LOGGER}Exception Occurred while generating column :: {e}")
            logging.info(traceback.print_exc())

        return segmentationDF  # columns ['reas_product_id', 'segment_count']


    @staticmethod
    def rename_the_inputDF(segmentationInputDF:pd.DataFrame()):
        try:
            logging.info(f"{Constants.SEGMENTATION_LOGGER}<renaming Column Initiated>")
            mapping = {Constants.OLD_PRODUCT_COLUMN:Constants.PRODUCT_ID_COLUMN,Constants.OLD_USER_COLUMN:Constants.USER_ID_COLUMN,Constants.SEGMENT_LABEL_COLUMN:Constants.SEGMENT_ID_COLUMN}
            segmentationInputDF.rename(columns= mapping,inplace=True)
            logging.info(f"{Constants.SEGMENTATION_LOGGER}<renaming Column Completed>")
        except Exception as e:
            logging.exception(f"{Constants.SEGMENTATION_LOGGER}Exception occurred while renaming columns :: {e}")
            logging.info(traceback.print_exc())
        return segmentationInputDF  # columns ['reas_product_id', 'reas_user_id', 'segment_id']




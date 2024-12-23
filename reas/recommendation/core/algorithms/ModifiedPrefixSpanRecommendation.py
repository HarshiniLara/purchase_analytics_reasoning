
import pandas as pd
import numpy as np
import logging
import traceback
import time

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.PrefixSpan import  PrefixSpan
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.ReferenceCustomerExtractor import groupBySequence
from src.PurchaseAnalytics.reas.recommendation.utils import Constants
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model import ModifiedPrefixSpan
from src.PurchaseAnalytics.reas.recommendation.utils.ResultConverter import convert_next_buy_result_format, \
    return_next_buy_empty_data


def modifiedPrefixSpan(transactionDF: pd.DataFrame, minimum_support, userAnalysisObj, reas_id, ref_customer=True):
    resultAsDF = None
    resultWithReferenceCustomerAsDF = None
    productsByUserDF = None
    model_start_time = time.time()
    logging.info(f"REAS :: ModifiedPrefixSpan :: Model started for  {reas_id} :: start time is  {model_start_time} ")
    logging.info(f"REAS :: ModifiedPrefixSpan :: Model started for  {reas_id} :: Minimum support :: {minimum_support} ")
    ReasInputTransactionDataset = transactionDF
    if minimum_support is not None:

        try:
            productsByUserDF = processed_ProductWithUserNB(ReasInputTransactionDataset)
            sortedProductByTimeStampDF = loadFinalInput(ReasInputTransactionDataset)
            ItemAsList = [j for i in sortedProductByTimeStampDF['items'] for j in i]
            resultAsList = ModifiedPrefixSpan.PrefixSpan(ItemAsList, minSup=minimum_support)
            resultAsDF = process_result_ToDF(resultAsList).reset_index()
            if not resultAsDF.empty:
                mapping = {resultAsDF.columns[0]: Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN,
                           resultAsDF.columns[1]: Constants.FREQUENCY_COLUMN}
                resultAsDF = resultAsDF.rename(columns=mapping)
                logging.info(f"REAS :: ModifiedPrefixSpan :: Model immediate results  :: {resultAsDF} ")
                logging.info(f"REAS :: ModifiedPrefixSpan :: Model immediate results pattern count :: {len(resultAsDF)} ")
            else:
                logging.info(f"REAS :: ModifiedPrefixSpan :: {reas_id} :: No result found for Given Dataset")
                logging.info(f"REAS :: ModifiedPrefixSpan :: {reas_id} :: Started Running PrefixSpan ")
                ps_start_time = time.time()
                logging.info(f"REAS :: PrefixSpan :: <Model initiated> :: Start :: {ps_start_time} ")
                pattern_finder = PrefixSpan(ItemAsList, 2)
                pattern_finder.find_sequence_patterns()
                resultAsDF = pattern_finder.results_to_dataframe()
                ps_end_time = time.time()
                logging.info(f"REAS :: PrefixSpan :: <Model Completed> :: End :: {ps_end_time} ")
                logging.info(f"REAS :: PrefixSpan :: Total time taken is :: End :: {ps_end_time - ps_start_time} ")
                if resultAsDF is not None:
                    logging.info(f"REAS :: PrefixSpan :: model  result pattern count :: {resultAsDF}")
                    logging.info(f"REAS :: PrefixSpan :: model  result pattern count :: {len(resultAsDF)} ")
                else:
                    logging.info(f"REAS :: PrefixSpan :: {reas_id} :: No result found for Given Dataset  ")

            model_end_time = time.time()
            logging.info(f"REAS :: ModifiedPrefixSpan :: Model Completed for  {reas_id} :: End time is  {model_end_time} ")
            logging.info(
                f"REAS :: ModifiedPrefixSpan :: Model Training Completed  for  {reas_id} ::  Total time taken  is  {(model_end_time - model_start_time)} ")
        except Exception as e:
            logging.exception(
                f"REAS :: ModifiedPrefixSpan LOGGER :: {reas_id} :: Exception occurred while processing input dataset {e} ")
            logging.info(f"exception details ::{traceback.print_exc()}")

        if ref_customer and resultAsDF is not None:
            ref_start_time = time.time()
            logging.info(
                f"REAS :: ModifiedPrefixSpan :: Reference Customer started for  {reas_id} :: start time is  {ref_start_time} ")
            try:
                productsByUserDFNB = productsByUserDF.copy(deep=True)
                resultAsDFNB = resultAsDF.copy(deep=True)
                userAnalysisObjDFNB = userAnalysisObj.UserAnalysedDF
                resultWithReferenceCustomerAsDF = groupBySequence(productsByUserDFNB, resultAsDFNB, userAnalysisObjDFNB)
            except Exception as e:
                logging.exception(
                    f"REAS :: ModifiedPrefixSpan LOGGER :: {reas_id}::Exception occurred while processing Reference customer {e}")
                logging.info(f"exception details ::{traceback.print_exc()}")
                return None, return_next_buy_empty_data(resultWithReferenceCustomerAsDF)
            ref_end_time = time.time()
            logging.info(
                f"REAS :: ModifiedPrefixSpan :: Reference Customer completed for  {reas_id} :: End time is  {ref_end_time} ")
            logging.info(
                f"REAS :: ModifiedPrefixSpan :: Reference Customer completed for  {reas_id} ::  Total time take  is  {(ref_end_time - ref_start_time)} ")
        else:
            resultWithReferenceCustomerAsDF = None
        if resultWithReferenceCustomerAsDF is not None and len(resultWithReferenceCustomerAsDF) > 0:
            converted_result = convert_next_buy_result_format(resultWithReferenceCustomerAsDF)
            logging.info(f"REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan results {converted_result}")
            logging.info(f"REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan results length {len(converted_result)}")
            if converted_result is not None and len(converted_result) > 0:
                return resultAsDF, converted_result
            else:
                return None, None
        else:
            logging.info(f"REAS :: ModifiedPrefixSpan :: {reas_id} :: No result found for Given Dataset")

        logging.info("REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan results None")
        logging.info("REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan results length -> 0")
        if resultAsDF is not None and len(resultAsDF) > 0:
            if resultWithReferenceCustomerAsDF is not None and len(resultWithReferenceCustomerAsDF) > 0:
                return resultAsDF, resultWithReferenceCustomerAsDF
            else:
                return resultAsDF, None
        else:
            return None, None
    else:
        logging.info("REAS :: ModifiedPrefixSpan LOGGER :: Minimum Support --> 1 :: The results length -> 0")
        return None, None


def processed_ProductWithUserNB(transactionDF: pd.DataFrame):
    productsByUserLong = transactionDF.sort_values(by=Constants.TIMESTAMP_COLUMN, ascending=False).groupby(
        Constants.USER_ID_COLUMN).agg({Constants.PRODUCT_ID_COLUMN: list}).reset_index()
    productsByUserLong = productsByUserLong[productsByUserLong[Constants.PRODUCT_ID_COLUMN].map(len) > 1]
    return productsByUserLong


def loadFinalInput(transactionDF: pd.DataFrame):
    productByTimeStampDF = transactionDF.groupby([Constants.TIMESTAMP_COLUMN, Constants.USER_ID_COLUMN])[
        Constants.PRODUCT_ID_COLUMN].apply(lambda x: np.unique(x).tolist()).reset_index(
        name=Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN)
    sortedProductByTimeStamp = productByTimeStampDF.sort_values(
        by=[Constants.USER_ID_COLUMN, Constants.TIMESTAMP_COLUMN], ascending=False)
    sortedProductByTimeStamp['internal'] = sortedProductByTimeStamp[Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN].astype(str)
    sortedProductByTimeStamp = sortedProductByTimeStamp.drop_duplicates(subset=[Constants.USER_ID_COLUMN, 'internal'])
    sortedProductByTimeStamp.drop(columns='internal', axis=1, inplace=True)
    sortedProductByTimeStamp = sortedProductByTimeStamp.groupby([Constants.USER_ID_COLUMN])[Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN].apply(list).reset_index()
    # print("Reference to", [j for i in sortedProductByTimeStamp['items'] for j in i])
    return sortedProductByTimeStamp


def process_result_ToDF(resultAsList):
    df = pd.DataFrame()
    for i in resultAsList:
        for j in i:
            if type(j) is list:
                for i in j:
                    temp_df = pd.DataFrame.from_dict(i, orient='index')
                    df = df.append(temp_df)

    return df


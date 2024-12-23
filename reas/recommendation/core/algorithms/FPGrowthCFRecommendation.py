import pandas as pd
import numpy as np
import logging
import traceback
import time
from itertools import product
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.FPGrowthModel.fpgrowth import fpgrowth
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.FPGrowthModel.transactionencoder import TransactionEncoder
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.ReferenceCustomerExtractor import groupbyPattern
from src.PurchaseAnalytics.reas.recommendation.utils import Constants
from src.PurchaseAnalytics.reas.recommendation.utils.ResultConverter import convert_FP_growth_result_format, \
    return_empty_data


def fp_growth_cf(dataset, minimum_support, userAnalysisObj, reas_id, ref_customer = True ):
    """
    customer who bought also bought
    :param dataset: dataset with columns names changed from engine
    :param minimum_support: constant minimum support = 0.01
    :param userAnalysisObj: user analysis object
    :param reas_id: unique id
    :param ref_customer : Boolean
    :return: itemsets, itemsets with reference customer
    """

    productWithUserDS = None
    resultsCommonProcessedDF = None
    resultWithReferenceCustomerAsDF = None
    resultAsDF = pd.DataFrame()
    model_start_time = time.time()
    logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER ::Model started for {reas_id} ::started time is {model_start_time} ")
    logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER ::Model started for {reas_id} ::Minimum support :: {minimum_support} ")
    ReasInputTransactionDataset = dataset
    if minimum_support is not None:
        try:
            productWithUserDS = processed_ProductWithUser(ReasInputTransactionDataset)
            encoded_df = encode_input_dataset(productWithUserDS)
            resultItemset = fpgrowth(encoded_df, minimum_support, use_colnames=True)
            if type(resultItemset) is str:
                logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: {resultItemset}")
                resultItemset = pd.DataFrame()
            if not resultItemset.empty:
                resultsCommonProcessedDF = common_post_process_results(resultItemset)
                resultAsDF = processExplodedDF(resultsCommonProcessedDF)
                logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: Model immediate results :: {resultAsDF}")
                logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: Model immediate results :: {len(resultAsDF)}")
            else:
                ref_customer = False
                resultAsDF = None
                logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: {reas_id} :: No results found for Given Dataset ")

            model_end_time = time.time()
            logging.info(
                f"REAS :: FPGrowthCFRecommendation LOGGER :: Model Completed for {reas_id} :: End time is {model_end_time}")
            logging.info(
                f"REAS :: FPGrowthCFRecommendation LOGGER :: Model Training Completed for {reas_id} :: Total time taken is {(model_end_time - model_start_time)}")
        except Exception as e:
            logging.exception(
                f"REAS :: FPGrowthCFRecommendation LOGGER :: {reas_id} :: <Exception occurred while Training the Model>", e)
            logging.info(f"exception details ::{traceback.print_exc()}")
        if ref_customer and resultsCommonProcessedDF is not None:
            ref_start_time = time.time()
            logging.info(f"REAS ::FPGrowthCFRecommendation :: Reference Customer started for {reas_id} :: Start time is {ref_start_time} ")
            try:
                encodedPatternDF = processReferenceCustomerInput(resultsCommonProcessedDF)
                userByProductsDF = productWithUserDS.copy(deep=True)
                userAnalysesDF = userAnalysisObj.UserAnalysedDF
                resultWithReferenceCustomerAsDF = groupbyPattern(userByProductsDF, encodedPatternDF, userAnalysesDF)
                if resultWithReferenceCustomerAsDF is not None:
                    resultWithReferenceCustomerAsDF.rename(columns={Constants.PRODUCT_ID_COLUMN:Constants.PRODUCT_COLUMN,Constants.PATTERN_LIST_COLUMN:Constants.FPGROWTH_PRODUCT_COLUMN,Constants.USER_LIST_COLUMN:Constants.REFERENCE_COLUMN},inplace=True)
                ref_end_time = time.time()
                logging.info(
                    f"REAS :: FPGrowthCFRecommendation LOGGER :: Reference Customer completed for  {reas_id} :: End time is  {ref_end_time} ")
                logging.info(
                    f"REAS :: FPGrowthCFRecommendation LOGGER :: Reference Customer completed for  {reas_id} ::  Total time take  is  {(ref_end_time - ref_start_time)} ")
            except Exception as e:
                logging.exception(
                    f"REAS :: FPGrowthCFRecommendation LOGGER :: {reas_id} :: <Exception occurred while Running Reference Customer> :: {e}" )

        else:
            resultWithReferenceCustomerAsDF = None
        if resultWithReferenceCustomerAsDF is not None:
            converted_result = convert_FP_growth_result_format(resultWithReferenceCustomerAsDF)
            logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF results {converted_result}")
            logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF results length  {len(converted_result)}")
            return resultAsDF, converted_result
        else:
            logging.info(f"REAS :: FPGrowthCFRecommendation LOGGER :: No result found for the given transaction")

        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCFRecommendation results None")
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCFRecommendation results length -> 0")
        return resultAsDF, resultWithReferenceCustomerAsDF
    else:
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: Minimum support --> 1 :: The results length -> 0")
        return None, None

def processed_ProductWithUser(dataset:pd.DataFrame):
    try:
        # logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Processing input dataset started>")
        df = dataset.groupby(Constants.USER_ID_COLUMN)[
            Constants.PRODUCT_ID_COLUMN].apply(lambda x: np.unique(x).tolist())
        df = df.to_frame().reset_index()
        df = df[df[Constants.PRODUCT_ID_COLUMN].map(len) > 1]
        df.rename(columns={Constants.PRODUCT_ID_COLUMN: Constants.FPGROWTH_PRODUCT_COLUMN}, inplace=True)
        # logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Processing input dataset completed>")
        return df
    except Exception as e:
        logging.error("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: Exception occurred while processing input dataset", e)
        logging.info(traceback.print_exc())



def encode_input_dataset(productWithUserDS: pd.DataFrame):
    try:
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Encoding the input dataset started>")
        # processed_df = pre_process_productWithUser(dataset)
        processed_df = productWithUserDS.drop([Constants.USER_ID_COLUMN], axis=1)
        processed_df[Constants.FPGROWTH_PRODUCT_COLUMN] = processed_df[
            Constants.FPGROWTH_PRODUCT_COLUMN].apply(lambda x: list(map(str, x)))
        itemsColumnAsList = [x for x in processed_df[Constants.FPGROWTH_PRODUCT_COLUMN]]
        te = TransactionEncoder()
        te_ary = te.fit(itemsColumnAsList).transform(itemsColumnAsList)
        df = pd.DataFrame(te_ary, columns=te.columns_)
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Encoding the input dataset Completed>")
        return df
    except Exception as e:
        logging.info(
            "REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: Exception occurred while encoding input dataset")
        logging.info(traceback.print_exc())







def common_post_process_results(resultItemset: pd.DataFrame):
    try:
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <common_post_process_results intiated>")
        resultItemset = resultItemset.sort_values(by='support', ascending=False)
        resultItemset[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN] = resultItemset[
            Constants.FPGROWTH_PRODUCT_RESULT_COLUMN].apply(list)
        sortedresultItemset = resultItemset[resultItemset[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN].map(len) > 1].reset_index(drop=True)
        tempDF = sortedresultItemset.copy(deep=True)
        # tempDF = resultItemset.copy(deep=True)
        tempDF[Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN] =tempDF[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN]
        ExplodedDF = tempDF.explode(Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN)
        ExplodedDF[Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN] = ExplodedDF[
            Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN].astype(int)
        ExplodedDF[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN] = ExplodedDF[
            Constants.FPGROWTH_PRODUCT_RESULT_COLUMN].apply(lambda x : list(map(int, [y for y in x])))
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <common_post_process_results completed>")
        return ExplodedDF

    except Exception as e:
        logging.exception(f"REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: Exception occurred while common post processing :: {e}")
        logging.info(traceback.print_exc())


def processExplodedDF(ExplodedDF: pd.DataFrame):
    try:
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <processing Exploded DF initiated>")
        ExplodedDF = ExplodedDF.groupby([Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN])[
            Constants.FPGROWTH_PRODUCT_RESULT_COLUMN].apply(lambda x: np.unique(x).tolist()).reset_index()
        ExplodedDF['internal'] = ExplodedDF[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN].apply(lambda x: list(set(sum(x, []))))
        ExplodedDF  = ExplodedDF.drop([Constants.FPGROWTH_PRODUCT_RESULT_COLUMN], axis=1)
        ExplodedDF[Constants.FPGROWTH_PRODUCT_COLUMN] = ExplodedDF[[Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN, 'internal']].apply(lambda x:[i for i in x['internal'] if i != x[
            Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN]], axis=1)
        processedExplodeDF = ExplodedDF.drop(['internal'],axis=1)
        processedExplodeDF.rename(columns={Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN:Constants.PRODUCT_COLUMN},inplace=True)
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <processing Exploded DF completed>")
        return processedExplodeDF
    except Exception as e:
        logging.exception(f"REAS :: FPGrowthCFRecommendation LOGGER ::FPGrowthCF :: Exception occurred while processing Exploded Dataframe {e} ")
        logging.info(traceback.print_exc())


def processReferenceCustomerInput(ExplodedDF:pd.DataFrame):
    try:
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Processing Reference Customer Initiated>")
        ExplodedDFCopy = ExplodedDF.copy(deep=True)
        ExplodedDFCopy = ExplodedDF.explode(Constants.FPGROWTH_PRODUCT_RESULT_COLUMN)
        ExplodedDFGrouped = ExplodedDFCopy.groupby(Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN)
        encodedPatternDF = pd.DataFrame()
        tempList = []
        seriesDF = pd.Series(tempList)
        for i in ExplodedDFGrouped.groups:
            tempDf = ExplodedDFGrouped.get_group(i)
            productA = tempDf[Constants.FPGROWTH_EXPLODED_PRODUCT_COLUMN]
            productB = tempDf[Constants.FPGROWTH_PRODUCT_RESULT_COLUMN]
            l1, l2 =list(set(productA)), list(set(set(productB)^set(productA)))
            output = list(product(l1, l2))
            for i in output:
                tempList.append(list(i))
        sortedlist = [sorted(item) for item in tempList]
        sortedlist = list(set(map(tuple, sortedlist)))
        tempSeries = pd.Series(sortedlist)
        seriesDF = seriesDF.append(tempSeries,ignore_index=True).apply(list)
        encodedPatternDF= seriesDF.to_frame(Constants.PATTERN_COLUMN).reset_index(drop=True)
        encodedPatternDF[Constants.PATTERN_CODE_COLUMN] = [i for i in range(encodedPatternDF.shape[0])]
        logging.info("REAS :: FPGrowthCFRecommendation LOGGER :: FPGrowthCF :: <Processing Reference Customer Completed>")
        return encodedPatternDF
    except Exception as e:
        logging.exception(f"REAS :: FPGrowthCFRecommendation :: FPCFGrowth :: Exception occurred while processReferenceCustomerInput :: {e}")
        logging.info(traceback.print_exc())












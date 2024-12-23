import pandas as pd
import logging

from src.PurchaseAnalytics.commons.algorithms.min_support_predictor.min_support_predictor_fpgrowth import \
    MinimumSupportPredictor
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.FPGrowthCFRecommendation import \
    processed_ProductWithUser as cwbabprocess
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.FPGrowthRecommendation import \
    processed_ProductWithUser as fbtprocess
from src.PurchaseAnalytics.reas.recommendation.utils import Constants

from src.PurchaseAnalytics.commons.algorithms.dynamic_fpgrowth.dynamic_minsup_fpgrowth import DynamicMinsupFPGrowth, compare_fpgrowth_algorithms


class RecommendationEngine:
    @staticmethod
    def get_pre_processed_df(transactionDF, userDF, col_msg, is_user_concat=True, is_product_concat=True):
        try:
            timeStampColumn = col_msg["transaction"]["time_stamp_column"]
            productColumn = col_msg["transaction"]["product_column"]
            userColumn = col_msg["transaction"]["user_column"]
            uniqueColumn = col_msg["transaction"]["unique_column"]

            transactionDF.drop(columns=uniqueColumn, inplace=True)
            transactionDF.rename(columns={timeStampColumn: 'reas_timestamp', productColumn: 'reas_product_id',
                                          userColumn: 'reas_user_id'}, inplace=True)
            transactionDF['reas_timestamp'] = transactionDF['reas_timestamp'].apply(lambda x: pd.Timestamp(x, unit='ms'))
            user_uniqueColumn = col_msg["user"]["unique_column"]

            userDF.rename(columns={user_uniqueColumn: 'reas_user_id'}, inplace=True)
            userDF['reas_user_id'] = userDF['reas_user_id'].astype(int)

            transactionDFCOPY = pd.DataFrame()
            if transactionDF.empty:
                logging.info(
                    f"REAS :: RecommendationEngine :: pre-processing :: <No rows Found or Empty Transaction Dataset>")
            else:
                if is_user_concat:
                    logging.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <initiated>")
                    transactionDF['reas_user_id'] = transactionDF['reas_user_id'].str.split(',')
                    transactionDF = transactionDF.explode('reas_user_id')
                    transactionDF = transactionDF[transactionDF['reas_user_id'].apply(lambda x: x != '' and len(x) > 0)]

                    transactionDF.dropna(inplace=True)
                    transactionDFCOPY = transactionDF.explode('reas_user_id')
                    transactionDFCOPY['reas_user_id'] = transactionDFCOPY['reas_user_id'].astype(int)
                    transactionDFCOPY.dropna(subset=['reas_user_id'], axis=0, inplace=True)
                    logging.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <completed>")

                if is_product_concat:
                    logging.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <initiated>")
                    transactionDF['reas_product_id'] = transactionDF['reas_product_id'].str.split(',')
                    transactionDF = transactionDF.explode('reas_product_id')
                    transactionDF = transactionDF[
                        transactionDF['reas_product_id'].apply(lambda x: x != '' and len(x) > 0)]

                    transactionDF.dropna(inplace=True)
                    transactionDFCOPY = transactionDF.explode('reas_product_id')
                    transactionDFCOPY['reas_product_id'] = transactionDFCOPY['reas_product_id'].astype(int)
                    transactionDFCOPY['reas_user_id'] = transactionDFCOPY['reas_user_id'].astype(int)
                    transactionDFCOPY.dropna(subset=['reas_product_id'], axis=0, inplace=True)
                    logging.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <completed>")

                else:
                    logging.info(
                        f"REAS :: RecommendationEngine :: pre-processing :: No concatenation in user and product")
                    transactionDFCOPY = transactionDF
            logging.info(f"\n\n\n\n The transaction DF pre-processed columns\n\n {transactionDFCOPY.columns}\n\n")

            return transactionDFCOPY, userDF

        except Exception as e:
            logging.exception(f"\n\n\n\n exception while pre-processing df Exception :: \n\n {e}\n\n")
            return pd.DataFrame(), pd.DataFrame()

    @staticmethod
    def get_min_supports(transactionDF):
        try:
            transactionDFCopy = transactionDF.copy(deep=True)
            logging.info(
                f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: The input shape transaction DF is {transactionDFCopy.shape}")
            if not transactionDFCopy.empty:
                CWBABtransactionDFAsList = cwbabprocess(transactionDFCopy)
                if CWBABtransactionDFAsList is not None and len(CWBABtransactionDFAsList) != 0:
                    CWBABobj = MinimumSupportPredictor(itemsets=CWBABtransactionDFAsList['items'])
                    req_patterns_count = Constants.REQ_PATTERN_FOR_MIN_SUPPORT_PREDICTION
                    cwbab_min_support, cwbab_min_support_dict = CWBABobj.get_ms_by_patterns_count(req_patterns_count)
                    logging.info(f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Minimum Support Model for CWBAB output Dictionary :: {cwbab_min_support_dict} ")
                    logging.info(f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Minimum Support Model for CWBAB output  :: {cwbab_min_support} ")
                    cwbab_patterns_count = 0
                    if cwbab_min_support_dict is not None and len(cwbab_min_support_dict) > 0:
                        cwbab_patterns_count = cwbab_min_support_dict[cwbab_min_support]
                    logging.info(
                            f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Patterns count for CWBAB output  :: {cwbab_patterns_count} ")
                    if cwbab_patterns_count > Constants.REQ_PATTERN_FOR_MIN_SUPPORT_PREDICTION:
                        cwbab_min_support = Constants.MINIMUM_SUPPORT
                    cwbab_support = cwbab_min_support
                    next_buy_support = cwbab_support
                else:
                    logging.info(
                        f"REAS :: Recommendation Engine ::Get Minimum Support Predictor :: Processed transaction is Empty for CWBAB  :: Setting constants value")
                    cwbab_support = Constants.MINIMUM_SUPPORT
                    next_buy_support = cwbab_support
                FBT_transactionDFList = fbtprocess(transactionDFCopy)


                if FBT_transactionDFList is not None and len(FBT_transactionDFList) != 0:
                    fbtobj = MinimumSupportPredictor(itemsets=FBT_transactionDFList['items'])
                    req_patterns_count = Constants.REQ_PATTERN_FOR_MIN_SUPPORT_PREDICTION
                    fbt_min_support, fbt_min_support_dict = fbtobj.get_ms_by_patterns_count(req_patterns_count)
                    logging.info(f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Minimum Support Model for FBT output Dictionary :: {fbt_min_support_dict} ")
                    logging.info(f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Minimum Support Model for FBT output  :: {fbt_min_support} ")
                    fbt_patterns_count = 0
                    if fbt_min_support_dict is not None and len(fbt_min_support_dict) > 0:
                        fbt_patterns_count = fbt_min_support_dict[fbt_min_support]
                    logging.info(
                        f"REAS :: Recommendation Engine :: Get Minimum Support Predictor :: Patterns count for FBT output  :: {fbt_patterns_count} ")
                    if fbt_patterns_count > Constants.REQ_PATTERN_FOR_MIN_SUPPORT_PREDICTION:
                        fbt_min_support = Constants.MINIMUM_SUPPORT
                    fbt_support = fbt_min_support

                else:
                    logging.info(
                        f"REAS :: Recommendation Engine ::Get Minimum Support Predictor :: Processed transaction is Empty for FBT :: Setting constants value")
                    fbt_support = Constants.MINIMUM_SUPPORT


            else:
                logging.info(
                    f"REAS :: Recommendation Engine ::Get Minimum Support Predictor :: Input transaction is Empty  :: Setting constants value")
                cwbab_support = Constants.MINIMUM_SUPPORT
                fbt_support = Constants.MINIMUM_SUPPORT
                next_buy_support = Constants.MINIMUM_SUPPORT

            result = {
                "cwbab_support": cwbab_support,
                "fbt_support": fbt_support,
                "next_buy_support": next_buy_support
            }
            logging.info(f"REAS :: Recommendation Engine :: Minimum Support calculated :: {result}")

            return result
        except Exception as e:
            logging.info(f"REAS :: Recommendation Engine :: Exception while calculating minimum support :: {e}")

import json
import pickle

import pandas as pd

from src.PurchaseAnalytics.reas.recommendation.BulkProbabilityAndDatePrediction import get_bulk_prediction_FBT
from src.PurchaseAnalytics.reas.recommendation.NextPurchaseDate import get_next_purchase_date
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.ReferenceCustomerPredictionService import \
    predict_next_buy, get_next_purchase_product
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.SimilarUserRecommendation import similarity_train, \
    similarity_predict
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.FPGrowthCFRecommendation import fp_growth_cf
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.FPGrowthRecommendation import fp_growth
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.ModifiedPrefixSpanRecommendation import \
    modifiedPrefixSpan
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.RebuyRecommendation import rebuyRecommendationTrain

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.UserAnalysis import analyzerUser
import logging

from src.PurchaseAnalytics.reas.recommendation.engine.RecommendationEngine import RecommendationEngine
from src.PurchaseAnalytics.reas.recommendation.utils import Constants
from src.PurchaseAnalytics.similarity.dataUtils.similarityInput import SimilarityInput

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d]   %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.DEBUG,
)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


def _construct():
    pass


def main():
    # Input  df

    # transactionDF = pd.read_csv('/Users/jai-16318/Desktop/recommendation/transaction.csv')
    # userDF = pd.read_csv('/Users/jai-16318/Desktop/recommendation/user.csv')
    # # first_buy_data = pd.read_csv('/Users/deepan-11678/Downloads/ReasDataset/first_buy_data.csv')

    # ABM TESTING
    transactionDF = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/won_transaction_data.parquet')
    userDF = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/whom_data.parquet')
    lostDF = pd.read_csv('/Users/jai-16318/Documents/recommendation_data/ABM/lost_transaction_data.csv')
    print("lostDF \n\n", lostDF)
    print("userDF\n\n", userDF.columns)
    print("transactionDF\n\n", transactionDF)
    reas_id = 10012
    userConcat = False
    productConcat = False
    minimum_support = 0.25
    # transactionDF['reas_timestamp'] = transactionDF['reas_timestamp'].apply(lambda x: pd.Timestamp(x))


    userDF.rename(columns={'abm_account_id': 'reas_user_id'}, inplace=True)
    transactionDF.rename(columns={'abm_account_id': 'reas_user_id'}, inplace=True)
    transactionDF.rename(columns={'closingdate': 'reas_timestamp'}, inplace=True)
    transactionDF.rename(columns={'productid': Constants.PRODUCT_ID_COLUMN}, inplace=True)
    transactionDF.drop(columns=['potentialid'], inplace=True)
    transactionDF['reas_timestamp'] = transactionDF['reas_timestamp'].apply(lambda x: pd.Timestamp(x))
    print("transactionDF\n\n", transactionDF)
    # print("lostDF \n\n", lostDF)")
    transactionDFCOPY = transactionDF
    if userConcat:
        # transactionDF['reas_user_id'] = transactionDF['reas_user_id'].apply(
        #     lambda x: ([int(i) for i in x.split(',') if i.strip() != ''][0]) if x.strip() != "" and ',' in x else float("NaN"))

        transactionDF['reas_user_id'] = transactionDF['reas_user_id'].str.split(',')
        transactionDF = transactionDF.explode('reas_user_id')
        transactionDF = transactionDF[transactionDF['reas_user_id'].apply(lambda x: x != '' and len(x) > 0)]
        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode('reas_user_id')
        transactionDFCOPY['reas_user_id'] = transactionDFCOPY['reas_user_id'].astype(int)
        transactionDFCOPY.dropna(subset=['reas_user_id'], axis=0, inplace=True)
        print("transactionDFCOPY::\n\n", transactionDFCOPY)
    if productConcat:
        # transactionDF['reas_product_id'] = transactionDF['reas_product_id'].apply(
        #     lambda x: ([int(i) for i in x.split(',') if i.strip() != ''][0]) if x.strip() != "" and ',' in x else float("NaN"))
        transactionDF['reas_product_id'] = transactionDF['reas_product_id'].str.split(',')
        transactionDF = transactionDF.explode('reas_product_id')
        transactionDF = transactionDF[transactionDF['reas_product_id'].apply(lambda x: x != '' and len(x) > 0)]
        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode('reas_product_id')
        transactionDFCOPY['reas_product_id'] = transactionDFCOPY['reas_product_id'].astype(int)
        transactionDFCOPY['reas_user_id'] = transactionDFCOPY['reas_user_id'].astype(int)
        # transactionDFCOPY['reas_user_id'] = transactionDFCOPY['reas_user_id'].astype(int)
        transactionDFCOPY.dropna(subset=['reas_product_id'], axis=0, inplace=True)
        print("transactionDFCOPY::\n\n", transactionDFCOPY)
    else:
        transactionDFCOPY = transactionDF

    print("transactionDFCOPY::\n\n", transactionDFCOPY.dtypes)
    a = RecommendationEngine.get_min_supports(transactionDFCOPY)
    print(f"a is {a}  ")
    # transactionDFCOPY.to_csv('/Users/deepan-11678/Downloads/transactionsProcessed.csv')
    # User Analysis
    userDFCopy2 = userDF.copy(deep=True)
    # userDF.rename(columns={'CONTACTID': 'reas_user_id'}, inplace=True)
    # transactionDF.rename(columns={'USERCOLUMN': 'reas_user_id'}, inplace=True)
    # transactionDF.rename(columns={'CLOSINGDATE': 'reas_timestamp'}, inplace=True)
    # transactionDF.rename(columns={'PRODUCTCOLUMN': Constants.PRODUCT_ID_COLUMN}, inplace=True)
    # transactionDF.drop(columns=['POTENTIALID'], inplace=True)
    transactionDF['reas_timestamp'] = transactionDF['reas_timestamp'].apply(lambda x: pd.Timestamp(x))
    userAnalysis, userAnalysisObj = analyzerUser(userDF, transactionDFCOPY, reas_id)
    print("userAnalysisObj::\n", userAnalysisObj.UserAnalysedDF)

    # Similar Users
    similarity_input = SimilarityInput()
    similarity_input.setConfigId("10012")
    similarity_input.setDataset(
        dataFrame=userDFCopy2,
        uniqueColumn="reas_user_id",
    )
    #
    model, extracted_df = similarity_train(similarity_input, transactionDFCOPY, userAnalysis)
    print("modelll", model)
    similarity_test_input = SimilarityInput()
    similarity_test_input.setConfigId("2")
    similarity_test_input.setDataset(
        dataFrame=userDFCopy2,
        uniqueColumn="reas_user_id",
    )
    resultDF = similarity_predict(userDFCopy2, transactionDFCOPY, similarity_input, similarity_test_input, model,
                                  extracted_df, True)
    # resultDF.to_csv("/Users/jai-16318/Desktop/NEMO/first_buy_results.csv")
    print("result -- --- -- \n\n\n", resultDF)

    # # REBUY
    # # model = pickle.load(open('/Users/deepan-11678/Downloads/ReasDataset/RebuyGlobalModelPython.pkl', 'rb'))
    # # result = rebuyRecommendationTrain(transactionDF, 12345, "6,7", model)
    # # print("rebuy resuult :\n\n", result)
    #
    # # Next Buy [Modified PrefixSpan]
    # print("transactions_df", transactionDFCOPY)
    # print("minimum_support", minimum_support)
    # nextBuyresultDF, nextBuyWithReferenceCustomer = modifiedPrefixSpan(transactionDFCOPY, minimum_support,
    #                                                                    userAnalysisObj, reas_id, ref_customer=True)
    # # print("nextBuyresultDF \n", nextBuyresultDF)
    # print("nextBuyWithReferenceCustomer \n", nextBuyWithReferenceCustomer)
    # [111111000000095444, 111111000000095445, 111111000000095446]
    # prediction_result = get_next_purchase_product([111111000000095444], nextBuyWithReferenceCustomer)
    # print("prediction_result \n", prediction_result)
    # next_buy_bulk_results = predict_next_buy(123,
    #                  transactionDFCOPY,
    #                  pd.DataFrame(nextBuyWithReferenceCustomer),
    #                  column_names)

    # Customer who Bought Als Bought
    # CWBABResult, CWBABWithReferenceCustomer = fp_growth_cf(transactionDFCOPY, minimum_support, userAnalysisObj, reas_id,
    #                                                        ref_customer=True)
    # print("CWBABResult \n", CWBABWithReferenceCustomer)

    min_support = RecommendationEngine.get_min_supports(transactionDFCOPY)
    min_support = min_support['fbt_support']
    print(f"fbt - minimum",min_support)
    # Frequently Bought Together
    FBResult, FBWithReferenceCustomer = fp_growth(transactionDFCOPY, 0.25, userAnalysisObj, reas_id,
                                                  ref_customer=True)
    patterns = pd.DataFrame(FBWithReferenceCustomer)
    patterns = patterns[["items", 'product']]
    print("FBWithReferenceCustomer \n", patterns)

    column_names = {
        "user_column": "reas_user_id",
        "product_column": "reas_product_id",
        "recommended_products_column": "recommended_products",
        "probability_column": "purchase_probability",
        "next_purchase_date_column": "next_date"
    }
    print("patternDf\n\n", patterns , "\n\n lost \n\n", lostDF)
    bulk_prediction_results = patterns.merge(lostDF,
                                             how='inner',
                                             left_on='product',
                                             right_on='reas_product_id')
    bulk_prediction_results = bulk_prediction_results.rename(
        columns={'items': 'recommended_products'})
    bulk_prediction_results = bulk_prediction_results[['reas_user_id',
                                                       'reas_product_id',
                                                       'recommended_products']]
    print("transactionDFCOPY111\n\n", transactionDFCOPY)
    next_purchase_dateDF = get_next_purchase_date(transactionDFCOPY)
    print("next_purchase_dateDF  \n\n\n ", next_purchase_dateDF)
    prediction_input = pd.DataFrame({"reas_user_id":111111000000069725,"reas_product_id": 111111000000067739,"recommended_products":[[111111000000067740]]})
    result = get_bulk_prediction_FBT(prediction_input, transactionDFCOPY, next_purchase_dateDF, column_names)
    print("???\n\n", result['result_df'])



if __name__ == '__main__':
    main()
pd.date_range(start='2023-01-01', end='2023-12-31', periods=10)

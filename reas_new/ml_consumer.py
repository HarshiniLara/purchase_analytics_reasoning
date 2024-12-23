import json

import pandas as pd

from resources.handlers.data.DatasetProvider import DatasetProvider
from src.PurchaseAnalytics.reas_new.engine import Engine
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.dataset import Dataset
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.transaction import Transaction

logger = ReasLogger('MultiModel Logger')


def preprocess(transactionDF, user_column, product_column):
    transactionDFCOPY = pd.DataFrame()
    is_user_concat = True
    is_product_concat = True
    if is_user_concat:
        logger.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <initiated>")
        transactionDF[user_column] = transactionDF[user_column].str.split(',')
        transactionDF = transactionDF.explode(user_column)
        transactionDF = transactionDF[transactionDF[user_column].apply(lambda x: x != '' and len(x) > 0)]

        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode(user_column)
        transactionDFCOPY[user_column] = transactionDFCOPY[user_column].astype(int)
        transactionDFCOPY.dropna(subset=[user_column], axis=0, inplace=True)
        logger.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <completed>")

    if is_product_concat:
        logger.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <initiated>")
        transactionDF[product_column] = transactionDF[product_column].str.split(',')
        transactionDF = transactionDF.explode(product_column)
        transactionDF = transactionDF[
            transactionDF[product_column].apply(lambda x: x != '' and len(x) > 0)]

        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode(product_column)
        transactionDFCOPY[product_column] = transactionDFCOPY[product_column].astype(int)
        transactionDFCOPY[user_column] = transactionDFCOPY[user_column].astype(int)
        transactionDFCOPY.dropna(subset=[product_column], axis=0, inplace=True)
        logger.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <completed>")
    return transactionDFCOPY


def consume_demo_call(consumed_msg):
    logger.info(f" Demo consumer Consumed the message Successfully \n\n {consumed_msg} \n\n ")
    # consumed_msg = json.loads(message)
    reas_id = consumed_msg['recommendation_id']
    engine = Engine(reas_id)
    reas_input = Input()
    zgId = consumed_msg["zg_id"]
    logger.info(f"Consumer started for zgid - {zgId} :: reas_id - {reas_id}")
    try:
        dsp = DatasetProvider()
        user_dataset = dsp.get_pandas_df(consumed_msg['training_path'])
        transaction_dataset = dsp.get_pandas_df(consumed_msg['won_transaction_path'])
        product_dataset = dsp.get_pandas_df(consumed_msg['won_transaction_path'])
        # user_dataset = pd.read_csv(consumed_msg['user']['training_path'])
        # transaction_dataset = pd.read_csv(consumed_msg['transaction']['won_transaction_path'])
        # product_dataset = pd.read_csv(consumed_msg['product']['training_path'])

        transaction_dataset[consumed_msg['transaction']['user_column']] = transaction_dataset[
            consumed_msg['transaction']['user_column']].astype(str) + ','
        transaction_dataset[consumed_msg['transaction']['product_column']] = transaction_dataset[
            consumed_msg['transaction']['product_column']].astype(str) + ','

        # preprocess
        transaction_dataset = preprocess(transactionDF=transaction_dataset, user_column=consumed_msg['transaction']['user_column'], product_column=consumed_msg['transaction']['product_column'])

        # print(f"{user_dataset.to_string()}\n{transaction_dataset.to_string()}\n{product_dataset.to_string()}")
        # Set user data
        user_data = Dataset(dataset=user_dataset, unique_column=consumed_msg['user']['unique_column'])
        reas_input.set_user(user_data)

        # Set transaction data
        transaction_data = Transaction()
        transaction_data.set_user_column(consumed_msg['transaction']['user_column'])
        transaction_data.set_product_column(consumed_msg['transaction']['product_column'])
        transaction_data.set_time_stamp_column(consumed_msg['transaction']['time_stamp_column'])
        transaction_data.get_transaction_data().set_dataset(transaction_dataset)
        reas_input.set_transaction(transaction_data)

        # Set product data
        product_data = Dataset(dataset=product_dataset, unique_column=consumed_msg['product']['unique_column'])
        reas_input.set_product(product_data)

        # Set holiday list
        reas_input.set_holidays(consumed_msg['holiday_list'])

        reas_training_output = engine.train(input_data=reas_input)
        # print(f"reas training output - {json.dumps(reas_training_output.multi_model_info, indent=4)}")
        return reas_training_output

    except Exception as e:
        logger.info(f"Consumer failed for {zgId} ::")
        logger.exception(f"Consumer failed for {zgId} :: {e}")


# msg = {
#     "zg_id": "141276718",
#     "recommendation_id": "1829783000025036024",
#     "transaction": {
#         "unique_column": "potential_id",
#         "time_stamp_column": "reas_timestamp",
#         "product_column": "reas_product_id",
#         "user_column": "reas_user_id",
#         "is_user_concat": True,
#         "is_product_concat": True,
#         "won_transaction_path": "/Users/jai-16318/Desktop/NewRepo/CrmIntelligencePy/NumericAnalytics/src/PurchaseAnalytics/transaction_data.csv"
#     },
#     "user": {
#         "unique_column": "CONTACTID",
#         "training_path": "/Users/jai-16318/Desktop/NewRepo/CrmIntelligencePy/NumericAnalytics/src/PurchaseAnalytics/user_data.csv"
#     },
#     "product": {
#         "unique_column": "PRODUCTCOLUMN",
#         "training_path": "/Users/jai-16318/Desktop/NewRepo/CrmIntelligencePy/NumericAnalytics/src/PurchaseAnalytics/product_data.csv"
#     },
#     "holiday_list": [
#         8,
#         9
#     ],
#     "callback_class_name": "com.zoho.crm.feature.recommendation.listener.RecommendationPythonListener",
#     "to_be_trained": [
#         "USER_ANALYSIS",
#         "FREQUENT_BUY",
#         "NEXT_BUY",
#         "FIRST_BUY",
#         "RE_BUY",
#         "CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT",
#         "REASONING_MODEL",
#         "REFERENCE_CUSTOMERS"
#     ],
#     "to_be_predict": [],
#     "version": 2
# }
#
#
# if __name__ == '__main__':
#     consume_demo_call(msg)
import json
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from src.PurchaseAnalytics.reas_new.core.config.recommender import Recommender
from src.PurchaseAnalytics.reas_new.core.data.transaction import Transaction
from src.PurchaseAnalytics.reas_new.engine import Engine
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.dataset import Dataset
from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput

# from src.PurchaseAnalytics.reas_new.feature.crm.builder.data.training_dataset import TrainingDataset
# from src.PurchaseAnalytics.reas_new.feature.crm.builder.data.transaction_dataset import TransactionDataset
import logging


def preprocess(transactionDF, user_column, product_column):
    transactionDFCOPY = pd.DataFrame()
    is_user_concat = True
    is_product_concat = True
    if is_user_concat:
        logging.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <initiated>")
        transactionDF[user_column] = transactionDF[user_column].str.split(',')
        transactionDF = transactionDF.explode(user_column)
        transactionDF = transactionDF[transactionDF[user_column].apply(lambda x: x != '' and len(x) > 0)]

        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode(user_column)
        transactionDFCOPY[user_column] = transactionDFCOPY[user_column].astype(int)
        transactionDFCOPY.dropna(subset=[user_column], axis=0, inplace=True)
        logging.info(f"REAS :: RecommendationEngine :: pre-processing :: userConcat :: <completed>")

    if is_product_concat:
        logging.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <initiated>")
        transactionDF[product_column] = transactionDF[product_column].str.split(',')
        transactionDF = transactionDF.explode(product_column)
        transactionDF = transactionDF[
            transactionDF[product_column].apply(lambda x: x != '' and len(x) > 0)]

        transactionDF.dropna(inplace=True)
        transactionDFCOPY = transactionDF.explode(product_column)
        transactionDFCOPY[product_column] = transactionDFCOPY[product_column].astype(int)
        transactionDFCOPY[user_column] = transactionDFCOPY[user_column].astype(int)
        transactionDFCOPY.dropna(subset=[product_column], axis=0, inplace=True)
        logging.info(f"REAS :: RecommendationEngine :: pre-processing :: productConcat :: <completed>")
    return transactionDFCOPY


if __name__ == '__main__':

    logger = ReasLogger("MultiModel Logger")


    # Function to generate a basic user/product dataset
    def generate_dataset(num_records: int, category: str) -> pd.DataFrame:
        data = {
            f"{'user' if category == 'user' else 'product'}ID": [f"user_{i}" if category == 'user' else f"product_{i}"
                                                                 for i in
                                                                 range(1, num_records + 1)],
            f"{'user' if category == 'user' else 'product'}_feature_1": [random.randint(1, 100) for _ in
                                                                         range(num_records)],
            f"{'user' if category == 'user' else 'product'}_feature_2": [random.uniform(0, 1) for _ in
                                                                         range(num_records)]
        }
        return pd.DataFrame(data)


    # Function to generate a random transaction dataset with timestamp
    def generate_transaction_dataset(dataset1: pd.DataFrame, dataset2: pd.DataFrame, num_mappings: int) -> pd.DataFrame:
        mappings = []

        for _ in range(num_mappings):
            id_a = random.choice(dataset1["userID"])
            id_b = random.choice(dataset2["productID"])
            timestamp = datetime(2024, 1, 1) + timedelta(
                days=random.randint(0, 365),  # Random day within a year
                hours=random.randint(0, 23),  # Random hour
                minutes=random.randint(0, 59),  # Random minute
                seconds=random.randint(0, 59)  # Random second
            )
            mappings.append((id_a, id_b, timestamp))

        return pd.DataFrame(mappings, columns=["reas_user_id", "reas_product_id", "reas_time_stamp"])


    # Generate synthetic dataset
    # !!!!Uncomment the below lines to generate synthetic data!!!!
    # user_dataset = generate_dataset(100, "user")
    # product_dataset = generate_dataset(100, "pro")
    # transaction_dataset = generate_transaction_dataset(user_dataset, product_dataset, 1000)
    # user_unique_column = "userID"
    # product_unique_column = "productID"

    # Local Zoho Test Dataset
    user_dataset = pd.read_parquet('/Users/jai-16318/Downloads/summary/user_df.parquet')
    product_dataset = pd.read_parquet('/Users/jai-16318/Downloads/summary/product_df.parquet')
    transaction_dataset = pd.read_parquet('/Users/jai-16318/Downloads/summary/transaction_df.parquet')

    print(
        f"user_dataset - {user_dataset.columns}\nproduct_dataset - {product_dataset.columns}\ntransaction_dataset - {transaction_dataset.columns}\n\n\n")
    print(
        f"user_dataset - \n{user_dataset.to_string()}\nproduct_dataset - \n{product_dataset.to_string()}\ntransaction_dataset - \n{transaction_dataset.to_string()}\n\n\n")


    transaction_dataset['closingdate'] = pd.to_datetime(transaction_dataset['closingdate'])

    # Localize the datetime to UTC (if it is not already in UTC)
    # transaction_dataset['closingdate'] = transaction_dataset['closingdate'].dt.tz_localize('UTC')
    #
    # # Convert to US Pacific Time
    # transaction_dataset['closingdate'] = transaction_dataset['closingdate'].dt.tz_convert('US/Pacific')

    user_unique_column = "abm_account_id"
    product_unique_column = "productid"
    transaction_user_column = "abm_account_id"
    transaction_product_column = "linkingmxn2"
    transaction_timestamp_column = "closingdate"

    # user_dataset = user_dataset.head(2)
    # product_dataset = product_dataset.head(2)
    # transaction_dataset = transaction_dataset.head(2)

    # issue dataset
    # user_dataset = pd.read_parquet('/Users/jai-16318/Desktop/CACHE/multimodel_dataset/log/whom_data.parquet')
    # product_dataset = pd.read_parquet('/Users/jai-16318/Desktop/CACHE/multimodel_dataset/log/what_data.parquet')
    # transaction_dataset = pd.read_parquet('/Users/jai-16318/Desktop/CACHE/multimodel_dataset/log/won_transaction_data.parquet')
    # transaction_dataset = preprocess(transactionDF=transaction_dataset)
    print(
        f"user_dataset - {user_dataset.columns}\nproduct_dataset - {product_dataset.columns}\ntransaction_dataset - {transaction_dataset.columns}\n\n\n")
    print(
        f"user_dataset - \n{user_dataset.to_string()}\nproduct_dataset - \n{product_dataset.to_string()}\ntransaction_dataset - \n{transaction_dataset.to_string()}\n\n\n")

    # user_unique_column = "CONTACTID"
    # product_unique_column = "PRODUCTID"
    # transaction_user_column = "USERCOLUMN"
    # transaction_product_column = "PRODUCTCOLUMN"
    # transaction_timestamp_column = "CLOSINGDATE"
    # print(transaction_dataset.columns)

    # Reas Input Instantiation
    training_input = Input()

    # Set user data
    user_data = Dataset(dataset=user_dataset, unique_column=user_unique_column)
    training_input.set_user(user_data)

    # Set product data
    product_data = Dataset(dataset=product_dataset, unique_column=product_unique_column)
    training_input.set_product(product_data)

    training_input.set_holidays(["2024-01-01", "2024-12-25"])

    # Set transaction data
    transaction_data = Transaction()
    transaction_data.set_user_column(transaction_user_column)
    transaction_data.set_product_column(transaction_product_column)
    transaction_data.set_time_stamp_column(transaction_timestamp_column)
    transaction_data.get_transaction_data().set_dataset(transaction_dataset)

    training_input.set_transaction(transaction_data)


    def default_serializer(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return str(obj)


    # Set mock values for prediction
    user_ids = [111111000000096036, 111111000000096044]
    user_features = [{}, {}]
    last_buy_ids = [111111000000072948, 111111000000072948]
    purchase_sequence = [[111111000000072938, 111111000000072948], [111111000000072943, 111111000000072948]]
    recommended_products = [[111111000000072938, 111111000000072948], [111111000000072938]]

    # Set mock values for prediction
    # user_ids = [922759000003149162]
    # user_features = [{'EMAILOPTOUT': 0, 'LEADSOURCE': 922871000000172125}]
    # # user_features = None
    # last_buy_ids = [922759000003123257]
    # purchase_sequence = [[922759000003123257]]
    # recommended_products = [[922759000003123259, 922759000003123256, 922759000003123255]]

    # lz  values for prediction
    # user_ids = [922871000008331473, 922871000008331474]
    # user_ids = [111111000000069351]
    # last_buy_ids = [111111000000069453]
    # # user_ids = [922871000008331473]
    # user_features = [{'EMAILOPTOUT': 1, 'LEADSOURCE': 922871000000002277},
    #                  {'EMAILOPTOUT': 0, 'LEADSOURCE': 922871000000172125}]
    # # last_buy_ids = []
    # # 922871000008331560, 922871000008331561
    # purchase_sequence = [[922871000008331560, 922871000008331561], [922871000008331561, 922871000008331562]]
    # recommended_products = [[922871000008331562, 922871000008331563], [922871000008331563]]

    chumma_obj = Engine(reas_id="123")
    reas_training_output = chumma_obj.train(input_data=training_input)
    print(f"reas training output status - {reas_training_output.status}")
    print(
        f"reas training output multi_model_info- {json.dumps(reas_training_output.multi_model_info, default=default_serializer, indent=4)}")
    print(f"reas training output multi_model_run_time- {reas_training_output.multi_model_run_time}")
    print(
        f"reas training output multi_model_name- {json.dumps(reas_training_output.model_names, default=default_serializer, indent=4)}\n\n\n")

    for key, val in reas_training_output.model_names.items():
        print(f"performance_metrics -{val.performance_metrics}")
        print(f"status - {val.status}")
        print(f"category - {val.category}")
        print(f"model_name - {val.model_name}")
        print(f"model_object - {val.model_object}\n\n\n")

    # print(f"reas training output multi_model_name- {reas_training_output.model_names['FREQUENT_BUY'].status}")

    single_prediction_input = PredictionInput()
    single_prediction_input.set_user_id(user_ids)
    single_prediction_input.set_last_buy_id(last_buy_ids)
    single_prediction_input.set_user_features(user_features)
    single_prediction_input.set_purchase_sequence(purchase_sequence)
    single_prediction_input.set_recommended_products(recommended_products)

    reas_prediction_output = chumma_obj.predict(training_output=reas_training_output,
                                                prediction_input=single_prediction_input)
    print(f"reas_prediction_output \n {reas_prediction_output} \n{type(reas_prediction_output)}\n")
    print(f"reas_prediction_output \n {json.dumps(reas_prediction_output, default=default_serializer, indent=4)}")

    # setting inputs for summary Next Buy
    nb_results = reas_prediction_output['predictions']['NEXT_BUY']['results']
    user_ids = []
    recommended_products = []
    purchase_probabilities = []

    for results in nb_results:
        user_ids.append(results['reas_user_id'])
        recommended_products.append(results['reas_recommended_products'])
        purchase_probabilities.append(results['purchase_probability'])

    single_prediction_input.set_purchase_probabilities(purchase_probabilities)
    single_prediction_input.set_recommended_products(recommended_products)
    single_prediction_input.set_summary_category('NEXT_BUY')
    summary_results = chumma_obj.predict(training_output=reas_training_output,
                                         prediction_input=single_prediction_input,
                                         to_be_predicted=[Recommender.SUMMARY])
    print(f"Next Buy summary_results - {json.dumps(summary_results, default=default_serializer, indent=4)}")

    # setting inputs for summary FREQUENT_BUY
    nb_results = reas_prediction_output['predictions']['FREQUENT_BUY']['results']
    user_ids = []
    recommended_products = []
    purchase_probabilities = []

    for results in nb_results:
        user_ids.append(results['reas_user_id'])
        recommended_products.append(results['reas_recommended_products'])
        purchase_probabilities.append(results['purchase_probability'])

    single_prediction_input.set_purchase_probabilities(purchase_probabilities)
    single_prediction_input.set_recommended_products(recommended_products)
    single_prediction_input.set_summary_category('FREQUENT_BUY')

    summary_results = chumma_obj.predict(training_output=reas_training_output,
                                         prediction_input=single_prediction_input,
                                         to_be_predicted=[Recommender.SUMMARY])
    print(f"FREQUENT_BUY summary_results - {json.dumps(summary_results, default=default_serializer, indent=4)}")

    # setting inputs for summary CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT

    cwbab_results = reas_prediction_output['predictions']['CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT']['results']
    user_ids = []
    recommended_products = []
    purchase_probabilities = []

    for results in cwbab_results:
        user_ids.append(results['reas_user_id'])
        recommended_products.append(results['reas_recommended_products'])
        purchase_probabilities.append(results['purchase_probability'])

    single_prediction_input.set_purchase_probabilities(purchase_probabilities)
    single_prediction_input.set_recommended_products(recommended_products)
    single_prediction_input.set_summary_category('CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT')

    summary_results = chumma_obj.predict(training_output=reas_training_output,
                                         prediction_input=single_prediction_input,
                                         to_be_predicted=[Recommender.SUMMARY])
    print(f"CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT summary_results - {json.dumps(summary_results, default=default_serializer, indent=4)}")

    # setting inputs for summary FIRST_BUY
    fb_results = reas_prediction_output['predictions']['FIRST_BUY']['results']
    user_ids = []
    recommended_products = []
    purchase_probabilities = []
    for results in fb_results:
        user_ids.append(results['reas_user_id'])
        recommended_products.append(results['reas_recommended_products'])
        purchase_probabilities.append(results['purchase_probability'])

    single_prediction_input.set_purchase_probabilities(purchase_probabilities)
    single_prediction_input.set_recommended_products(recommended_products)
    single_prediction_input.set_summary_category('FIRST_BUY')

    summary_results = chumma_obj.predict(training_output=reas_training_output,
                                         prediction_input=single_prediction_input,
                                         to_be_predicted=[Recommender.SUMMARY])
    print(f"FIRST_BUY summary_results - {json.dumps(summary_results, default=default_serializer, indent=4)}")

    # setting inputs for summary RE BUY
    fb_results = reas_prediction_output['predictions']['RE_BUY']['results']
    user_ids = []
    recommended_products = []
    dynamicKey = []
    nextBuyTime = []
    staticKey = []
    count = []
    for results in fb_results:
        user_ids.append(results['reas_user_id'])
        recommended_products.append(results['reas_product_id'])
        nextBuyTime.append(results['nextBuyTime'])
        dynamicKey.append(results['dynamicKey'])
        staticKey.append(results['staticKey'])
        count.append(results['count'])

    single_prediction_input.set_user_id(user_ids)
    single_prediction_input.set_dynamic_key(dynamicKey)
    single_prediction_input.set_next_buy_time(nextBuyTime)
    single_prediction_input.set_static_key(staticKey)
    single_prediction_input.set_count(count)
    single_prediction_input.set_recommended_products(recommended_products)
    single_prediction_input.set_summary_category('RE_BUY')

    summary_results = chumma_obj.predict(training_output=reas_training_output,
                                         prediction_input=single_prediction_input,
                                         to_be_predicted=[Recommender.SUMMARY])
    print(f"RE BUY summary_results - {json.dumps(summary_results, default=default_serializer, indent=4)}")

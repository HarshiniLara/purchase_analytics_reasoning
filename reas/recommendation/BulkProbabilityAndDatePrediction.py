import random
import time
from datetime import datetime

import pandas as pd
import logging
import warnings

from src.PurchaseAnalytics.reas.recommendation.NextPurchaseDate import get_next_purchase_date
from src.PurchaseAnalytics.reas.recommendation.PurchaseProbability import predict_purchase_probability_and_date_CWBAB, \
    predict_purchase_probability_and_date_FB, predict_purchase_probability_and_date_NB

warnings.filterwarnings("ignore")


def predict_purchase_probability_wrapper(reas_id, boughtProduct, recommendedProductList, transactionDF,
                                         next_purchase_date_df, prediction_method, recommendation_type):
    if (transactionDF is None) or (len(transactionDF) == 0):
        logging.info(
            f"REAS :: BulkProbabilityAndDatePrediction ::  {reas_id} transactionDF is empty")
        return None
    start = time.time()
    logging.info(
        f"REAS :: BulkProbabilityAndDatePrediction ::  {reas_id} purchase probability prediction started ")
    grouped_df = transactionDF.groupby('reas_user_id')['reas_product_id'].apply(list).reset_index()

    desired_rows = next_purchase_date_df[next_purchase_date_df['reas_user_id'] == reas_id]
    if desired_rows.empty:
        return None
    overallScore = desired_rows['OverallScore'].iloc[0]
    lastPurchaseDate = desired_rows['lastPurchaseDate'].iloc[0]

    purchase_probability = None
    if recommendation_type == 'FBT':
        purchase_probability = prediction_method(boughtProduct, recommendedProductList,
                                                 grouped_df, overallScore,
                                                 lastPurchaseDate)
        logging.info(f"FBT purchase_probability \n\n{purchase_probability}\n\n")
    else:
        nextPurchaseDay = desired_rows['NextPurchaseDate'].iloc[0]
        if not pd.isna(nextPurchaseDay):
            purchase_probability = prediction_method(boughtProduct, recommendedProductList,
                                                     grouped_df, overallScore,
                                                     lastPurchaseDate, nextPurchaseDay)
    end = time.time()
    logging.info(
        f"REAS :: BulkProbabilityAndDatePrediction ::  {reas_id} purchase probability prediction ended ")
    logging.info(f'total time taken for purchase probability is {start - end}')
    return purchase_probability


def bulk_prediction_wrapper(userDF, transactionDF, next_purchase_date_df, column_names, recommendation_type,
                            method_name):
    final_result = []
    for index, row in userDF.iterrows():
        reas_id = row[column_names['user_column']]
        boughtProduct = row[column_names['product_column']]
        recommendedProductList = row[column_names['recommended_products_column']]
        purchase_probability_result = predict_purchase_probability_wrapper(reas_id, boughtProduct,
                                                                           recommendedProductList,
                                                                           transactionDF,
                                                                           next_purchase_date_df,
                                                                           method_name,
                                                                           recommendation_type)
        result_row = {
            "userId": reas_id,
            'productId': boughtProduct,
            'results': purchase_probability_result
        }
        final_result.append(result_row)
    df = pd.DataFrame(final_result)
    extract_results(df)
    df = df.rename(columns={'userId': column_names['user_column'], 'productId': column_names['product_column'],
                            'recommendedProducts': column_names['recommended_products_column'],
                            'purchaseProbability': column_names['probability_column'],
                            'PurchaseDate': column_names['next_purchase_date_column']})
    res = {
        "result_df": df,
        "column_names": column_names
    }
    return res

def get_bulk_prediction_NB(userDF, transactionDF, next_purchase_date_df, column_names):
    final_result = []
    for index, row in userDF.iterrows():
        reas_id = row[column_names['user_column']]
        boughtProduct = row[column_names['product_sequence_column']]
        recommendedProduct = row[column_names['recommended_products_column']]
        purchase_probability_result = predict_purchase_probability_wrapper(reas_id, boughtProduct,
                                                                           recommendedProduct,
                                                                           transactionDF,
                                                                           next_purchase_date_df,
                                                                           predict_purchase_probability_and_date_NB,
                                                                           'NB')
        result_row = {
            "userId": reas_id,
            'product_sequence': boughtProduct,
            'productId': recommendedProduct,
            'results': purchase_probability_result
        }
        final_result.append(result_row)
    df = pd.DataFrame(final_result)
    df['recommendedProduct'], df['purchaseProbability'], df['PurchaseDate'] = zip(*df.apply(extract_results_NB, axis=1))
    df.drop(columns='results', inplace=True)
    df.drop(columns='recommendedProduct', inplace=True)
    df.rename(columns={'productId': 'recommendedProduct'}, inplace=True)
    df = df.rename(
        columns={'userId': column_names['user_column'], 'product_sequence': column_names['product_sequence_column'],
                 'recommendedProduct': column_names['recommended_products_column'],
                 'purchaseProbability': column_names['probability_column'],
                 'PurchaseDate': column_names['next_purchase_date_column']})
    res = {
        "result_df": df,
        "column_names": column_names
    }
    return res


def get_bulk_prediction_CWBAB(userDF, transactionDF, next_purchase_date_df, column_names):
    res = bulk_prediction_wrapper(userDF, transactionDF, next_purchase_date_df, column_names, 'CWBAB',
                                  predict_purchase_probability_and_date_CWBAB)
    return res


def get_bulk_prediction_FBT(userDF, transactionDF, next_purchase_date_df, column_names):
    res = bulk_prediction_wrapper(userDF, transactionDF, next_purchase_date_df, column_names, 'FBT',
                                  predict_purchase_probability_and_date_FB)
    return res


def extract_results_NB(row):
    results = row['results']
    if results is None:
        return None, None, None
    recommended_product = results.get('recommendedProduct', None)
    purchase_probability = results.get('purchaseProbability', None)
    purchase_date = results.get('PurchaseDate', None)
    return recommended_product, purchase_probability, purchase_date


def extract_results(probability_df):
    recommended_products_col = []
    purchase_probabilities_col = []
    purchase_dates_col = []
    for index, row in probability_df.iterrows():
        recommended_products = []
        purchase_probabilities = []
        purchase_dates = []
        result_list = row["results"]
        if result_list is not None:
            for item in result_list:
                if item is not None and len(item) > 0:
                    recommended_products.append(item['recommendedProduct'])
                    purchase_probabilities.append(item['purchaseProbability'])
                    purchase_dates.append(item['PurchaseDate'])
            recommended_products_col.append(recommended_products)
            purchase_probabilities_col.append(purchase_probabilities)
            purchase_dates_col.append(purchase_dates)
        else:
            recommended_products_col.append(None)
            purchase_probabilities_col.append(None)
            purchase_dates_col.append(None)
    probability_df['recommendedProducts'], probability_df['purchaseProbability'], probability_df['PurchaseDate'] = recommended_products_col,purchase_probabilities_col,purchase_dates_col
    probability_df.drop(columns='results', inplace=True)

def generate_sample_data(num_users, num_products, min_invoice_dates=5):
    data = []
    product_pool = [i for i in range(1, num_products + 1)]

    for user_id in range(1, num_users + 1):
        num_invoices = random.randint(min_invoice_dates, min_invoice_dates + 5)
        invoice_dates = [datetime(2023, random.randint(1, 12), random.randint(1, 28)) for _ in range(num_invoices)]

        # Generate a random product ID for each invoice
        product_ids = random.choices(product_pool, k=num_invoices)

        user_data = [(user_id, invoice_date, product_id) for invoice_date, product_id in
                     zip(invoice_dates, product_ids)]
        data.extend(user_data)

    df = pd.DataFrame(data, columns=['reas_user_id', 'reas_timestamp', 'reas_product_id'])
    return df


def generate_user_data(num_users, num_products, num_recommended_products=3):
    data = []
    product_pool = [i for i in range(1, num_products + 1)]

    for user_id in range(1, num_users + 1):
        bought_product = random.choice(product_pool)

        product_pool_copy = product_pool.copy()
        product_pool_copy.remove(bought_product)

        recommended_products = random.sample(product_pool_copy, num_recommended_products)

        data.append((user_id, bought_product, recommended_products))

    df = pd.DataFrame(data, columns=['reas_user_id', 'boughtProduct', 'recommendedProduct'])
    return df


def generate_nb_data(num_users, num_products, min_bought_products=1, max_bought_products=5,
                     num_recommended_products=3):
    data = []
    for user_id in range(1, num_users + 1):
        num_bought_products = random.randint(min_bought_products, max_bought_products)
        bought_products = [random.randint(1, num_products) for _ in range(num_bought_products)]

        recommended_products = random.randint(1, num_products)

        data.append((user_id, bought_products, recommended_products))

    df = pd.DataFrame(data, columns=['reas_user_id', 'boughtProduct', 'recommendedProduct'])
    return df


def main():
    transactionDF = generate_sample_data(10, 10, 3)
    userDF = generate_user_data(10, 10)
    # userDF = generate_nb_data(10, 10)
    dfcopy = transactionDF.copy(deep=True)
    print("dfdfdf\n\n\n", transactionDF.columns)
    print("user_df\n\n\n", userDF.columns)
    column_names_NB = {
        "user_column": "reas_user_id",
        "product_sequence_column": "boughtProduct",
        "recommended_products_column": "recommendedProduct",
        "probability_column": "purchase 123",
        "next_purchase_date_column": "next_date 123"
    }
    column_names = {
        "user_column": "reas_user_id",
        "product_column": "boughtProduct",
        "recommended_products_column": "recommendedProduct",
        "probability_column": "purchase 123",
        "next_purchase_date_column": "next_date 123"
    }
    #
    next_purchase_date_df = get_next_purchase_date(dfcopy)
    print("df-col\n\n\n", transactionDF.columns)

    result = get_bulk_prediction_CWBAB(userDF, transactionDF, next_purchase_date_df,column_names)
    # result = get_bulk_prediction_FBT(userDF, transactionDF, next_purchase_date_df, column_names)
    # result = get_bulk_prediction_NB(userDF, transactionDF, next_purchase_date_df, column_names_NB)
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    print("result __01\n\n\n", result['result_df'].to_string(), "\n\n")
    # result = result.rename(columns={'userId':column_names['user_column'], 'product_sequence': column_names['product_sequence_column'], 'recommendedProduct': column_names['recommended_products_column'], 'purchaseProbability': column_names['probability_column'], 'PurchaseDate': column_names['next_purchase_date_column']})
    # print("result __02\n\n\n", result.columns)
    # predict_next_purchase_date_CWBAB(1, [1, ], df)


if __name__ == '__main__':
    main()
#     user_id = 111111000000069725
#     product_id = 111111000000067739
#     # res = [{'recommendedProduct': 111111000000067740, 'purchaseProbability': 44, 'PurchaseDate': 1408752000000}]
#     res = []
#     df =  pd.DataFrame({
#             "userId":[user_id],
#             "productId" :[product_id],
#             "results":[res]
#     })
#     x = df['results'].map(extract_results)
#     print(tuple(zip(*x)))
#     a, b, c = zip(*x)
#     a1, b1, c1 = tuple(zip(*x))
#     print(type(a))
#     print(type(a1))
#     df['recommendedProducts'], df['purchaseProbability'], df['PurchaseDate'] = tuple(zip(*df['results'].map(extract_results)))
#     print("type :",type(df['purchaseProbability'].iloc[0]))
#     df.drop(columns=['results'],inplace=True)
#     print(df.to_string())
#     # main()

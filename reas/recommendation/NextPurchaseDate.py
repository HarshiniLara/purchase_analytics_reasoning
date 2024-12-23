from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.cluster import KMeans
import logging


def get_next_purchase_date(input_transactionDF):
    logging.info(f"input_transactionDF :: {len(input_transactionDF)}")
    if (input_transactionDF is None) or (len(input_transactionDF) == 0):
        logging.info(f"REAS :: NextPurchaseDate ::  transactionDF is empty or None")
        return None
    transactionDF = input_transactionDF.copy(deep=True)
    try:
        transactionDF.rename(columns={'reas_user_id': 'CustomerID'}, inplace=True)
        transactionDF.rename(columns={'reas_timestamp': 'InvoiceDate'}, inplace=True)
        logging.info(f"REAS :: NextPurchaseDate ::  prediction started")
        next_purchase_date = train_next_purchase_date(transactionDF)
        logging.info(f"REAS :: NextPurchaseDate ::  prediction completed")
        next_purchase_date.rename(columns={'CustomerID': 'reas_user_id'}, inplace=True)
        logging.info(f"REAS :: NextPurchaseDate ::  length of results {len(next_purchase_date)}")
        return next_purchase_date
    except Exception as e:
        logging.exception(f"REAS :: NextPurchaseDate ::  Insufficient transaction data Exception :: {e}")
    return None


def train_next_purchase_date(transactionDF):
    transactionDF['InvoiceDate'] = pd.to_datetime(transactionDF['InvoiceDate'])
    data = transactionDF.copy(deep=True)
    data2 = data.drop_duplicates()
    users = data.drop_duplicates('CustomerID').reset_index(drop=True)
    users = cluster_recency(users, data2)
    users = cluster_frequency(users, data)
    users['OverallScore'] = users['RecencyCluster'] + users['FrequencyCluster']

    daydiff_df = add_daydiff(data2)
    rename_training_columns(daydiff_df)
    columns = ['daydiff1', 'daydiff2', 'daydiff3']
    daydiff_df = add_mean_std(daydiff_df, columns)

    users = pd.merge(users, daydiff_df, on='CustomerID')
    users.rename(columns={'daydiff4': 'target'}, inplace=True)
    users['target_feature'] = users['target'].apply(map_target)
    users = users.drop('InvoiceDate', axis=1)
    users = users.drop('target', axis=1)

    X = users.drop('target_feature', axis=1)
    y = users['target_feature']
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    model = rf_classifier.fit(X, y)
    return predict_next_purchase_date(transactionDF, model)


def predict_next_purchase_date(transactionDF, model):
    transactionDF['InvoiceDate'] = pd.to_datetime(transactionDF['InvoiceDate'])
    data = transactionDF.copy(deep=True)
    data2 = data.drop_duplicates()
    users = data.drop_duplicates('CustomerID').reset_index(drop=True)

    cluster_recency(users, data2)
    users = cluster_frequency(users, data)

    users['OverallScore'] = users['RecencyCluster'] + users['FrequencyCluster']
    overall_score_df = users.copy(deep=True)
    daydiff_df = add_daydiff(data2)
    rename_prediction_columns(daydiff_df)
    # Rename the columns to match the expected output
    columns = ['daydiff1', 'daydiff2', 'daydiff3']
    daydiff_df = add_mean_std(daydiff_df, columns)

    users = pd.merge(users, daydiff_df, on='CustomerID')
    users = users.drop('InvoiceDate', axis=1)
    y_pred = model.predict(users)
    resultDF = convert_result(y_pred, users)
    last_purchase_date = transactionDF.groupby('CustomerID').InvoiceDate.max().reset_index()
    last_purchase_date.rename(columns={'InvoiceDate': 'lastPurchaseDate'}, inplace=True)
    last_purchase_date = last_purchase_date.merge(overall_score_df[['CustomerID', 'OverallScore']], on='CustomerID',
                                                  how='left')
    result_df = last_purchase_date.merge(resultDF, on='CustomerID', how='left')
    return result_df


def convert_result(y_pred, users):
    users['NextPurchaseDate'] = y_pred
    columns = ['CustomerID', 'NextPurchaseDate']
    users = users[columns]
    return users


def add_mean_std(daydiff_df, columns):
    daydiff_df['mean'] = daydiff_df[columns].mean(axis=1)
    daydiff_df['std'] = daydiff_df[columns].std(axis=1)
    df = daydiff_df.dropna()
    return df


def rename_prediction_columns(daydiff_df):
    daydiff_df.rename(
        columns={'daydiff2': 'daydiff1', 'daydiff3': 'daydiff2', 'daydiff4': 'daydiff3', 'daydiff5': 'daydiff4'},
        inplace=True)
    daydiff_df.drop('daydiff1', axis=1, inplace=True)
    daydiff_df.rename(columns={'daydiff2': 'daydiff1', 'daydiff3': 'daydiff2', 'daydiff4': 'daydiff3'}, inplace=True)

    daydiff_df['daydiff1'] = daydiff_df['daydiff1'].dt.days
    daydiff_df['daydiff2'] = daydiff_df['daydiff2'].dt.days
    daydiff_df['daydiff3'] = daydiff_df['daydiff3'].dt.days


def rename_training_columns(daydiff_df):
    if 'daydiff2' in daydiff_df.columns:
        daydiff_df.rename(columns={'daydiff2': 'daydiff1'}, inplace=True)
        daydiff_df['daydiff1'] = daydiff_df['daydiff1'].dt.days
    if 'daydiff3' in daydiff_df.columns:
        daydiff_df.rename(columns={'daydiff3': 'daydiff2'}, inplace=True)
        daydiff_df['daydiff2'] = daydiff_df['daydiff2'].dt.days
    if 'daydiff4' in daydiff_df.columns:
        daydiff_df.rename(columns={'daydiff4': 'daydiff3'}, inplace=True)
        daydiff_df['daydiff3'] = daydiff_df['daydiff3'].dt.days
    if 'daydiff5' in daydiff_df.columns:
        daydiff_df.rename(columns={'daydiff5': 'daydiff4'}, inplace=True)
        daydiff_df['daydiff4'] = daydiff_df['daydiff4'].dt.days


def add_daydiff(data2):
    data2.sort_values(by=['CustomerID', 'InvoiceDate'], inplace=True)
    data2 = data2.groupby('CustomerID').tail(5)

    data2['day_difference'] = data2.groupby('CustomerID')['InvoiceDate'].diff()

    # Pivot the DataFrame to get the day differences in separate columns
    data2['purchase_number'] = data2.groupby('CustomerID').cumcount() + 1
    daydiff_df = data2.pivot(index='CustomerID', columns='purchase_number', values='day_difference').add_prefix(
        'daydiff')

    # Reset the index if needed
    daydiff_df.reset_index(inplace=True)
    daydiff_df.drop('daydiff1', axis=1, inplace=True)
    return daydiff_df


def cluster_frequency(users, data):
    frequency = data.groupby('CustomerID').InvoiceDate.count().reset_index()
    frequency.columns = ['CustomerID', 'Frequency']
    users = pd.merge(frequency, users, on='CustomerID')
    cluster = 4
    if len(users) < 4:
        cluster = len(users)
    kmeans = KMeans(n_clusters=cluster)
    kmeans.fit(users[['Frequency']])
    users['FrequencyCluster'] = kmeans.predict(users[['Frequency']])
    users = order_cluster('FrequencyCluster', 'Frequency', users, True)
    return users


def cluster_recency(users, data2):
    last_purchase_date = data2.groupby('CustomerID').InvoiceDate.max().reset_index()
    users['Recency'] = (last_purchase_date['InvoiceDate'].max() - last_purchase_date['InvoiceDate']).dt.days
    cluster = 4
    if len(users) < 4:
        cluster = len(users)
    kmeans = KMeans(n_clusters=cluster)
    kmeans.fit(users[['Recency']])
    users['RecencyCluster'] = kmeans.predict(users[['Recency']])

    users = order_cluster('RecencyCluster', 'Recency', users, False)
    return users


def map_target(value):
    if 0 <= value <= 7:
        return 7
    elif 7 < value <= 14:
        return 14
    elif 14 < value <= 21:
        return 21
    elif 21 < value <= 28:
        return 28
    else:
        return 60


def order_cluster(cluster_field_name, target_field_name, df, ascending):
    df_new = df.groupby(cluster_field_name)[target_field_name].mean().reset_index()
    df_new = df_new.sort_values(by=target_field_name, ascending=ascending).reset_index(drop=True)
    df_new['index'] = df_new.index
    df_final = pd.merge(df, df_new[[cluster_field_name, 'index']], on=cluster_field_name)
    df_final = df_final.drop([cluster_field_name], axis=1)
    df_final = df_final.rename(columns={"index": cluster_field_name})
    return df_final


# def generate_sample_test_data(num_users, num_invoices_per_user, min_interval_days=2, max_interval_days=50):
#     data = []
#     for user_id in range(1, num_users + 1):
#         interval = random.randint(min_interval_days,
#                                   max_interval_days)  # Random interval between min_interval_days and max_interval_days
#         start_date = datetime(2023, random.randint(1, 12), random.randint(1, 28))  # Random start date in the year 2023
#         invoice_dates = [start_date + timedelta(days=interval * i) for i in range(num_invoices_per_user)]
#         data.extend([(user_id, date) for date in invoice_dates])
#
#     df = pd.DataFrame(data, columns=['CustomerID', 'InvoiceDate'])
#     return df
#
#
# def generate_sample_data(num_users, min_invoice_dates=2):
#     data = []
#     for user_id in range(1, num_users + 1):
#         num_invoices = random.randint(min_invoice_dates,
#                                       min_invoice_dates + 5)  # Random number of invoice dates between min_invoice_dates and min_invoice_dates + 5
#         invoice_dates = [datetime(2023, random.randint(1, 12), random.randint(1, 28)) for _ in
#                          range(num_invoices)]  # Random dates in the year 2023
#         data.extend([(user_id, date) for date in invoice_dates])
#
#     df = pd.DataFrame(data, columns=['reas_user_id', 'reas_timestamp'])
#     return df
#
#
# if __name__ == '__main__':
#     df = generate_sample_data(1, 3)
#     # df = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/lost_transaction_data.parquet')
#     # df.rename(
#     #     columns={'productid': 'reas_product_id', 'abm_account_id': 'reas_user_id', 'closingdate': 'reas_timestamp'},
#     #     inplace=True)
#     print("dfdfdf\n\n\n", df)
#     res = get_next_purchase_date(df)
#     print(res)

# df = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/lost_transaction_data.parquet')
#     df.rename(columns={'productid':'reas_product_id','abm_account_id':'reas_user_id','closingdate':'reas_timestamp'},inplace=True)
#     print("dfdfdf\n\n\n", df)
#
#     res = get_next_purchase_date(df)
#     print(res)
# # df = generate_sample_test_data(10, 5)
# # model = train_next_purchase_date(df)
# # predict_next_purchase_date(df,model)

import random
from datetime import datetime, timedelta

from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.cluster import KMeans
import logging
import warnings

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor

warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None


class NextPurchaseDateModel(Abstract):
    """
    A model to predict the next purchase date of users based on their transaction history.

    This class processes transaction data and uses a machine learning algorithm to predict the
    next purchase date for each user. It employs clustering techniques to segment users based
    on recency and frequency of purchases.
    """

    def __init__(self):
        """
        Initializes the NextPurchaseDateModel object.
        """
        super().__init__()
        self.training_results = None

    def pre_process(self, *args):
        pass

    def train(self, processed_input: InputProcessor):
        """
        Trains the model using the transaction data.

        Args:
            processed_input (InputProcessor): An instance of InputProcessor containing the transaction data.

        Returns:
            The results of the next purchase date prediction.
        """
        transactionDF = processed_input.get_transaction().get_transaction_data().get_dataset()
        results = self.get_next_purchase_date(transactionDF)
        return results

    def retrain(self):
        pass

    def predict(self, prediction_input: PredictionInput):
        """
        method for predicting next purchase date for given user id list
        parameters:
        self : trained model object
        prediction_input : PredictionInput object
        return:
        list of predicted next purchase date dictionaries
        example: [{'reas_user_id': 1, 'next_purchase_date': 1703376000000},
                {'reas_user_id': 2, 'next_purchase_date': None}]
        """
        user_ids = prediction_input.get_user_id()
        df = pd.DataFrame(self.training_results)
        output_list = []
        for user_id in user_ids:
            current_user_dict = {"reas_user_id": user_id, "next_purchase_date": None}
            user_row = df[df['reas_user_id'] == user_id]

            # If user is found and NextPurchaseDate is not NaN

            if not user_row.empty:
                npd_value = user_row['NextPurchaseDate'].values[0]
                if not pd.isna(npd_value):
                    next_purchase_date = pd.Timestamp(user_row['lastPurchaseDate'].values[0]) + timedelta(days=npd_value)
                    current_user_dict['next_purchase_date'] = int(next_purchase_date.timestamp() * 1000)
            output_list.append(current_user_dict)
        return output_list

    # from here next purchase date algorithm from version 1
    def get_next_purchase_date(self, input_transactionDF):
        """
        finds the next purchase date of a user in the given transaction dataframe
        the results(next purchase date) will be appended in the given input transaction df as a column.
        input parameters:
         1.input_transactionDF : type (pandas dataframe)
        """
        logging.info(f"input_transactionDF :: {len(input_transactionDF)}")
        if (input_transactionDF is None) or (len(input_transactionDF) == 0):
            logging.info(f"REAS :: NextPurchaseDate ::  transactionDF is empty or None")
            return None
        transactionDF = input_transactionDF.copy(deep=True)
        try:
            transactionDF.rename(columns={'reas_user_id': 'CustomerID'}, inplace=True)
            transactionDF.rename(columns={'reas_time_stamp': 'InvoiceDate'}, inplace=True)
            logging.info(f"REAS :: NextPurchaseDate ::  prediction started")
            next_purchase_date_results = self.train_next_purchase_date(transactionDF)
            logging.info(f"REAS :: NextPurchaseDate ::  prediction completed")
            next_purchase_date_results.rename(columns={'CustomerID': 'reas_user_id'}, inplace=True)
            logging.info(f"REAS :: NextPurchaseDate ::  length of results {len(next_purchase_date_results)}")
            if isinstance(next_purchase_date_results, pd.DataFrame):
                if len(next_purchase_date_results) > 0:
                    self.training_results = next_purchase_date_results.to_dict(orient='list')
                    return self
            return self
        except Exception as e:
            logging.exception(f"REAS :: NextPurchaseDate ::  Insufficient transaction data Exception :: {e}")
            return f"Insufficient transaction data for training Next Purchase Date"

    def train_next_purchase_date(self, transactionDF):
        """
        Trains a RandomForestClassifier to predict the next purchase date based on user transaction history.

        Args:
            transactionDF (pd.DataFrame): The transaction data as a pandas DataFrame.

        Returns:
            A DataFrame containing the predicted next purchase dates.
        """
        transactionDF['InvoiceDate'] = pd.to_datetime(transactionDF['InvoiceDate'])
        data = transactionDF.copy(deep=True)
        data2 = data.drop_duplicates()
        users = data.drop_duplicates('CustomerID').reset_index(drop=True)
        users = self.cluster_recency(users, data2)
        users = self.cluster_frequency(users, data)
        users['OverallScore'] = users['RecencyCluster'] + users['FrequencyCluster']

        daydiff_df = self.add_daydiff(data2)
        self.rename_training_columns(daydiff_df)
        columns = ['daydiff1', 'daydiff2', 'daydiff3']
        daydiff_df = self.add_mean_std(daydiff_df, columns)

        users = pd.merge(users, daydiff_df, on='CustomerID')
        users.rename(columns={'daydiff4': 'target'}, inplace=True)
        users['target_feature'] = users['target'].apply(self.map_target)
        users = users.drop('InvoiceDate', axis=1)
        users = users.drop('target', axis=1)

        X = users.drop('target_feature', axis=1)
        y = users['target_feature']
        rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        model = rf_classifier.fit(X, y)
        return self.predict_next_purchase_date(transactionDF, model)

    def predict_next_purchase_date(self, transactionDF, model):
        # transactionDF = transactionDF.head(4)
        # print("after truncated\n", transactionDF)
        """
        Predicts the next purchase date for each user using the trained model.

        Args:
            transactionDF (pd.DataFrame): The transaction data as a pandas DataFrame.
            model (RandomForestClassifier): The trained RandomForestClassifier model.

        Returns:
            A DataFrame containing the predicted next purchase dates.
        """
        transactionDF['InvoiceDate'] = pd.to_datetime(transactionDF['InvoiceDate'])
        data = transactionDF.copy(deep=True)
        data2 = data.drop_duplicates()
        users = data.drop_duplicates('CustomerID').reset_index(drop=True)

        self.cluster_recency(users, data2)
        users = self.cluster_frequency(users, data)

        users['OverallScore'] = users['RecencyCluster'] + users['FrequencyCluster']
        overall_score_df = users.copy(deep=True)
        daydiff_df = self.add_daydiff(data2)
        self.rename_prediction_columns(daydiff_df)
        # Rename the columns to match the expected output
        columns = ['daydiff1', 'daydiff2', 'daydiff3']
        daydiff_df = self.add_mean_std(daydiff_df, columns)

        users = pd.merge(users, daydiff_df, on='CustomerID')
        users = users.drop('InvoiceDate', axis=1)
        y_pred = model.predict(users)
        resultDF = self.convert_result(y_pred, users)
        last_purchase_date = transactionDF.groupby('CustomerID').InvoiceDate.max().reset_index()
        last_purchase_date.rename(columns={'InvoiceDate': 'lastPurchaseDate'}, inplace=True)
        last_purchase_date = last_purchase_date.merge(overall_score_df[['CustomerID', 'OverallScore']], on='CustomerID',
                                                      how='left')
        result_df = last_purchase_date.merge(resultDF, on='CustomerID', how='left')
        result_df.drop(columns=['OverallScore'], inplace=True)
        return result_df

    def convert_result(self, y_pred, users):
        """
        Converts the prediction results to a DataFrame.

        Args:
            y_pred (np.array): The predicted next purchase dates.
            users (pd.DataFrame): The user data.

        Returns:
            A DataFrame containing the CustomerID and the predicted NextPurchaseDate.
        """
        users['NextPurchaseDate'] = y_pred
        columns = ['CustomerID', 'NextPurchaseDate']
        users = users[columns]
        return users

    def add_mean_std(self, daydiff_df, columns):
        """
        Adds mean and standard deviation columns to the dataframe.

        Args:
            daydiff_df (pd.DataFrame): The dataframe containing day differences.
            columns (list): List of column names representing day differences.

        Returns:
            A DataFrame with added mean and standard deviation columns.
        """
        daydiff_df['mean'] = daydiff_df[columns].mean(axis=1)
        daydiff_df['std'] = daydiff_df[columns].std(axis=1)
        df = daydiff_df.dropna()
        return df

    def rename_prediction_columns(self, daydiff_df):
        """
        Renames columns for prediction data.

        Args:
            daydiff_df (pd.DataFrame): The dataframe containing day differences.
        """
        daydiff_df.rename(
            columns={'daydiff2': 'daydiff1', 'daydiff3': 'daydiff2', 'daydiff4': 'daydiff3', 'daydiff5': 'daydiff4'},
            inplace=True)
        daydiff_df.drop('daydiff1', axis=1, inplace=True)
        daydiff_df.rename(columns={'daydiff2': 'daydiff1', 'daydiff3': 'daydiff2', 'daydiff4': 'daydiff3'},
                          inplace=True)

        daydiff_df['daydiff1'] = daydiff_df['daydiff1'].dt.days
        daydiff_df['daydiff2'] = daydiff_df['daydiff2'].dt.days
        daydiff_df['daydiff3'] = daydiff_df['daydiff3'].dt.days

    def rename_training_columns(self, daydiff_df):
        """
        Renames columns for training data.

        Args:
            daydiff_df (pd.DataFrame): The dataframe containing day differences.
        """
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

    def add_daydiff(self, data2):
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

    def cluster_frequency(self, users, data):
        frequency = data.groupby('CustomerID').InvoiceDate.count().reset_index()
        frequency.columns = ['CustomerID', 'Frequency']
        users = pd.merge(frequency, users, on='CustomerID')
        cluster = 4
        if len(users) < 4:
            cluster = len(users)
        kmeans = KMeans(n_clusters=cluster)
        kmeans.fit(users[['Frequency']])
        users['FrequencyCluster'] = kmeans.predict(users[['Frequency']])
        users = self.order_cluster('FrequencyCluster', 'Frequency', users, True)
        return users

    def cluster_recency(self, users, data2):
        last_purchase_date = data2.groupby('CustomerID').InvoiceDate.max().reset_index()
        users['Recency'] = (last_purchase_date['InvoiceDate'].max() - last_purchase_date['InvoiceDate']).dt.days
        cluster = 4
        if len(users) < 4:
            cluster = len(users)
        kmeans = KMeans(n_clusters=cluster)
        kmeans.fit(users[['Recency']])
        users['RecencyCluster'] = kmeans.predict(users[['Recency']])

        users = self.order_cluster('RecencyCluster', 'Recency', users, False)
        return users

    def map_target(self, value):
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

    def order_cluster(self, cluster_field_name, target_field_name, df, ascending):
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
#         interval = random.randint(min_interval_days, max_interval_days)
#         start_date = datetime(2023, random.randint(1, 12), random.randint(1, 28))
#         invoice_dates = [start_date + timedelta(days=interval * i) for i in range(num_invoices_per_user)]
#         data.extend([(user_id, date) for date in invoice_dates])
#     return pd.DataFrame(data, columns=['CustomerID', 'InvoiceDate'])
#
#
# def generate_sample_data(num_users, min_invoice_dates=2):
#     data = []
#     for user_id in range(1, num_users + 1):
#         num_invoices = random.randint(min_invoice_dates, min_invoice_dates + 5)
#         invoice_dates = [datetime(2023, random.randint(1, 12), random.randint(1, 28)) for _ in range(num_invoices)]
#         data.extend([(user_id, date) for date in invoice_dates])
#     return pd.DataFrame(data, columns=['reas_user_id', 'reas_time_stamp'])
#
#
# if __name__ == '__main__':
#     # df = generate_sample_data(10, 3)
#     # df = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/lost_transaction_data.parquet')
#     # df.rename(
#     #     columns={'productid': 'reas_product_id', 'abm_account_id': 'reas_user_id', 'closingdate': 'reas_timestamp'},
#     #     inplace=True)
#     df = pd.read_csv("./npd_demo.csv")
#     df.drop(columns=["Unnamed: 0"], inplace=True)
#     # df.to_csv("./npd_demo.csv")
#     npd = NextPurchaseDateModel()
#     print("input df\n", df)
#     res = npd.get_next_purchase_date(df)
#     print(res.training_results)
#     prediction_results = res.predict([1, 2, 3])
#     print(f"prediction results - {prediction_results}")

# df = pd.read_parquet('/Users/jai-16318/Documents/recommendation_data/ABM/lost_transaction_data.parquet')
#     df.rename(columns={'productid':'reas_product_id','abm_account_id':'reas_user_id','closingdate':'reas_timestamp'},inplace=True)
#     print("dfdfdf\n\n\n", df)
#
#     res = get_next_purchase_date(df)
#     print(res)
# # df = generate_sample_test_data(10, 5)
# # model = train_next_purchase_date(df)
# # predict_next_purchase_date(df,model)

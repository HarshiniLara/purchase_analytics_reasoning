from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
import random
import logging
import traceback
import time
from src.PurchaseAnalytics.reas.recommendation.utils import ConfigVariables, Constants


def analyzerUser(userDataset, transactionDF, reas_id):
    transactionDFCopy = transactionDF.copy(deep=True)
    ReasUserDataset = userDataset.copy(deep=True)
    start = time.time()
    obj = UserAnalysis()
    clusterDs = pd.DataFrame()
    transactionAnalysisDF = None

    try:
        logging.info(f"REAS :: UserAnalysis :: <UserAnalysis analyzerUser method call Started for {reas_id} > :: start  time is :: {start}")
        logging.info(f"REAS :: UserAnalysis :: <Cluster extraction initiated> ")
        clusterDs = getRandomClusters(userDataset)
        logging.info(f"REAS :: UserAnalysis :: <Cluster extraction successful>")
        uniqueClustersCount = clusterDs[Constants.CLUSTER_ID_COLUMN].nunique()
        logging.info(f"REAS :: UserAnalysis :: {reas_id} :: <Number of Unique Clusters :  {uniqueClustersCount} >")
    except Exception as e:
        logging.exception(f"REAS :: UserAnalysis :: {reas_id}  <Training unsuccessful : Exception occurred > :: cause ::  {e}")
        logging.info(traceback.print_exc())
        logging.info(f"REAS :: UserAnalysis ::  <Assigning constant cluster>")
        # clusterDs = userDataset.rename(columns={userDatasetUniqueColumn: Constants.USER_ID_COLUMN})
        clusterDs[Constants.CLUSTER_ID_COLUMN] = Constants.IDENTICAL_CLUSTER_VALUE
        clusterDs = clusterDs[[Constants.USER_ID_COLUMN, Constants.CLUSTER_ID_COLUMN]]



    try:

        logging.info(f"REAS :: UserAnalysis :: <Longevity extraction initiated>")
        transactionAnalysisDF = getLongevity(transactionDFCopy)
        logging.info(f"REAS :: UserAnalysis :: <Longevity extraction successful>")
    except Exception as e:
        logging.exception(f"REAS :: UserAnalysis :: {reas_id} :: <Longevity extraction failed> : Exception occurred > "
                          f" :: cause ::{e} ")
        logging.info(f"REAS :: UserAnalysis :: {reas_id} :: <Assigning constant Longevity>")
        logging.info(traceback.print_exc())
        transactionAnalysisDF[Constants.LONGEVITY_COLUMN] = Constants.IDENTICAL_LONGEVITY_VALUE
        transactionAnalysisDF = transactionAnalysisDF[[Constants.USER_ID_COLUMN, Constants.LONGEVITY_COLUMN]]
    userAnalysedDataset = pd.merge(transactionAnalysisDF, clusterDs, on=Constants.USER_ID_COLUMN, how='inner')
    obj.UserAnalysedDF = userAnalysedDataset.copy(deep=True)
    obj.columnDescriptionMap, obj.BinnedDF, obj.CategoricalColumnsList, obj.NumericColumnsList = generate_Column_Description(ReasUserDataset,reas_id)
    end = time.time()
    logging.info(f"REAS :: UserAnalysis :: <UserAnalysis analyzerUser method call Ended for {reas_id} > :: End  time is :: {end}")
    logging.info(f"REAS :: UserAnalysis :: <UserAnalysis analyzerUser method call Completed for {reas_id} > :: Total time is taken is :: {(end -start)}")
    return userAnalysedDataset, obj


def generate_Column_Description(dataframe: pd.DataFrame, reas_id):
    try:
        start_time = time.time()
        logging.info(f"REAS :: UserAnalysis :: generate_Column_Description for {reas_id}:: <Generating column description map initiated> :: start time: {start_time}")
        dataframeCopy = dataframe.copy(deep=True)
        userDtypes = dataframeCopy.dtypes.to_dict()
        columnDescription = dict()
        partitions = []
        categoricalColumns = list()
        numericalColumns = list()
        dropcolumns= []
        for key, value in userDtypes.items():
            if key == Constants.USER_ID_COLUMN:
                columnDescription[key] = get_ColumnDescription(value, False, partitions)
                continue

            distinctValues = dataframeCopy[key].nunique()
            # distinctValues = len(pd.unique(dataframe[key]))

            if distinctValues == 1 or value in ["datetime64[ns]"]:
                columnDescription[key] = get_ColumnDescription(value, False, partitions)
                dropcolumns.append(key)

            elif value.name not in ["category", "object","O"]:
                value_ = dataframe[key].iloc[0]
                if len(str(value_).strip()) >= 9:
                    if distinctValues <= ConfigVariables.ELIGIBLE_NUMBER_OF_UNIQUE_VALUES:
                        categoricalColumns.append(key)
                        columnDescription[key] = get_ColumnDescription(value, True, partitions)
                    else:
                        columnDescription[key] = get_ColumnDescription(value, False, partitions)
                        categoricalColumns.append(key)

                elif distinctValues <= ConfigVariables.ELIGIBLE_NUMBER_OF_UNIQUE_VALUES:
                    categoricalColumns.append(key)
                    columnDescription[key] = get_ColumnDescription(value, True, partitions)

                else:
                    dataframeCopy[key], bins = getbins(dataframeCopy, key)
                    numericalColumns.append(key)
                    columnDescription[key] = get_ColumnDescription(value, True, bins)
            elif value.name in ["category", "object", "O"]:
                if distinctValues > ConfigVariables.ELIGIBLE_NUMBER_OF_UNIQUE_VALUES:
                    dropcolumns.append(key)
                    columnDescription[key] = get_ColumnDescription(value, False, partitions)
                    numericalColumns.append(key)
                else:
                    columnDescription[key] = get_ColumnDescription(value, True, partitions)
                    categoricalColumns.append(key)
            else:
                columnDescription[key] = get_ColumnDescription(value, False, partitions)
                categoricalColumns.append(key)


        logging.info(f"\n The categorical columns for {reas_id} are \n :: {categoricalColumns} \n")
        logging.info(f"\n The numerical columns are {reas_id} are \n:: {numericalColumns} \n")
        dataframeCopy.drop(columns=dropcolumns, axis=1, inplace=True)
        end_time = time.time()
        logging.info(f"REAS :: UserAnalysis :: generate_Column_Description for  {reas_id} :: <Generating column description map Completed> :: end time: {end_time}")
        logging.info(
            f"REAS :: UserAnalysis :: generate_Column_Description for {reas_id} :: <Generating column description map Completed> :: Total Time taken : {(end_time-start_time)}")
        return columnDescription, dataframeCopy, categoricalColumns, numericalColumns
    except Exception as e:
        logging.exception(f"REAS :: UserAnalysis :: Exception occurred while generatig column description map {reas_id} :: {e}")


def getRandomClusters(userDataset: pd.DataFrame):
    random.seed(42)
    logging.info(f"REAS :: UserAnalysis :: <getRandomClusters intiated> ")
    # userDataset = userDataset.rename(columns={uniqueColumn: Constants.USER_ID_COLUMN})
    userDataset[Constants.CLUSTER_ID_COLUMN] = userDataset[Constants.USER_ID_COLUMN].apply(lambda x: random.randint(1, Constants.CLUSTERS_SIZE))
    # userDataset[Constants.CLUSTER_ID_COLUMN] =1
    ClusteredDF = userDataset[[Constants.USER_ID_COLUMN, Constants.CLUSTER_ID_COLUMN]]
    logging.info(f"REAS :: UserAnalysis :: <getRandomClusters completed> ")
    return ClusteredDF


def get_ColumnDescription(dataType, isValid, partitions):
    return {
        'dataType': dataType,
        'isValid': isValid,
        'partitions': partitions
    }


# def getbins(dataframe, key):
#     bins = []
#     minimum = dataframe[key].min()
#     maximum = dataframe[key].max()
#     rangeInColumn = maximum - minimum
#     bins.append(minimum)
#     for i in range(0, ConfigVariables.NO_OF_BINS):
#         values = minimum + (rangeInColumn * i / ConfigVariables.NO_OF_BINS)
#         bins.append(values)
#
#     bins.append(maximum)
#     return bins

def getbins(dataframe, key):
    data, bins =pd.cut(dataframe[key], bins=ConfigVariables.NO_OF_BINS, labels=[i for i in range(
        ConfigVariables.NO_OF_BINS)], retbins=True)
    return data, bins

def calculateLongevity(groupedInputDf):
    logging.info(f"REAS :: UserAnalysis :: <calculateLongevity intiated> ")
    scaler = MinMaxScaler()
    # groupedInputDf[Constants.LAST_TRANSACTION_COLUMN] = pd.to_datetime(groupedInputDf[Constants.LAST_TRANSACTION_COLUMN])
    print("check-1", groupedInputDf.dtypes)
    groupedInputDf[[Constants.COUNT_COLUMN, Constants.FIRST_TRANSACTION_COLUMN, Constants.LAST_TRANSACTION_COLUMN]] = scaler.fit_transform(groupedInputDf[[
        Constants.COUNT_COLUMN, Constants.FIRST_TRANSACTION_COLUMN, Constants.LAST_TRANSACTION_COLUMN]])
    groupedInputDf[Constants.FEATURES_COLUMN] = [list(row) for _, row in groupedInputDf.iterrows()]  # features is column for reference only
    groupedInputDf[Constants.LONGEVITY_COLUMN] = groupedInputDf.apply(scoring, axis=1)
    groupedInputDf[Constants.LONGEVITY_COLUMN] = groupedInputDf[Constants.LONGEVITY_COLUMN].apply(lambda x: round(x, 2))
    longevityDF = groupedInputDf[[Constants.USER_ID_COLUMN, Constants.LONGEVITY_COLUMN]]
    logging.info(f"REAS :: UserAnalysis :: <calculateLongevity completed> ")
    return longevityDF


def scoring(groupedInputDf):
    return (groupedInputDf[Constants.COUNT_COLUMN] + groupedInputDf[Constants.FIRST_TRANSACTION_COLUMN] + (1 - groupedInputDf[
        Constants.LAST_TRANSACTION_COLUMN])) / 3


# def getAnalysis(analysisDF: pd.DataFrame):
#     print("outputtt\n\n",analysisDF)
#     logging.info(f"REAS :: UserAnalysis :: <getAnalysis initiated> ")
#     analysisDF = reformat_dates(analysisDF)
#     analysisDF[Constants.TIMESTAMP_COLUMN] = pd.to_datetime(
#         analysisDF[Constants.TIMESTAMP_COLUMN])
#     print("check-11",analysisDF.dtypes)
#     analysisDF[Constants.DATE_COLUMN] = analysisDF[Constants.TIMESTAMP_COLUMN].apply(
#         lambda x: (datetime.now() - x.replace(tzinfo=None)).days)
#     print("check-11",analysisDF.dtypes)
#     analysisDF = analysisDF.groupby([Constants.USER_ID_COLUMN, Constants.DATE_COLUMN]).agg([
#         Constants.FIRST_TRANSACTION_COLUMN]).reset_index()
#     print("check-11", analysisDF.dtypes)
#     groupedDF = analysisDF.groupby([Constants.USER_ID_COLUMN])[Constants.DATE_COLUMN].agg([
#         Constants.COUNT_COLUMN]).reset_index()
#     print("check-11", analysisDF.dtypes)
#     tempDF = analysisDF.groupby([Constants.USER_ID_COLUMN])[Constants.DATE_COLUMN].agg(
#         [Constants.FIRST_TRANSACTION_COLUMN, Constants.LAST_TRANSACTION_COLUMN]).reset_index()
#     print("check-11", analysisDF.dtypes)
#     groupedInputDf = pd.merge(groupedDF, tempDF, on=Constants.USER_ID_COLUMN, how='inner')
#     groupedOutputDf = calculateLongevity(groupedInputDf)
#     logging.info(f"REAS :: UserAnalysis :: <getAnalysis completed> ")
#     print("outputtt\n\n", groupedOutputDf)
#     return groupedOutputDf

# def getAnalysis(analysisDF: pd.DataFrame):
#     print("outputtt\n\n",analysisDF)
#     logging.info(f"REAS :: UserAnalysis :: <getAnalysis initiated> ")
#     grouped_df = analysisDF.groupby(Constants.USER_ID_COLUMN).size().reset_index(name=Constants.COUNT_COLUMN)
#     scaler = MinMaxScaler(feature_range=(0.1, 0.99))
#     grouped_df[Constants.LONGEVITY_COLUMN] = scaler.fit_transform(grouped_df[[Constants.COUNT_COLUMN]])
#     grouped_df[Constants.LONGEVITY_COLUMN] = grouped_df[Constants.LONGEVITY_COLUMN].round(2)
#     grouped_df = grouped_df.drop(columns=[Constants.COUNT_COLUMN])
#     logging.info(f"REAS :: UserAnalysis :: <getAnalysis completed> ")
#     print("outputtt\n\n", grouped_df)
#     return grouped_df

def getAnalysis(analysisDF: pd.DataFrame):
    print("outputtt\n\n",analysisDF)
    logging.info(f"REAS :: UserAnalysis :: <getAnalysis initiated> ")
    grouped_df = analysisDF.groupby(Constants.USER_ID_COLUMN).size().reset_index(name=Constants.COUNT_COLUMN)
    if len(grouped_df) > 0:
        scaler = MinMaxScaler(feature_range=(0.1, 0.99))
        grouped_df[Constants.LONGEVITY_COLUMN] = scaler.fit_transform(grouped_df[[Constants.COUNT_COLUMN]])

        grouped_df[Constants.LONGEVITY_COLUMN] = grouped_df[Constants.LONGEVITY_COLUMN].round(2)
        grouped_df = grouped_df.drop(columns=[Constants.COUNT_COLUMN])
    else:
        grouped_df[Constants.LONGEVITY_COLUMN] = 0
        grouped_df = grouped_df.drop(columns=[Constants.COUNT_COLUMN])
    logging.info(f"REAS :: UserAnalysis :: <getAnalysis completed> ")
    print("outputtt\n\n", grouped_df)
    return grouped_df



def getLongevity(transactionDF):
    logging.info(f"REAS :: UserAnalysis :: <getLongevity initiated> ")
    longevityDF = getAnalysis(transactionDF)
    logging.info(f"REAS :: UserAnalysis :: <getLongevity completed> ")
    return longevityDF


def reformat_dates(df: pd.DataFrame):
    logging.info(f"REAS :: UserAnalysis :: <reformat_dates initiated> ")
    df[Constants.TIMESTAMP_COLUMN] = pd.to_datetime(df[Constants.TIMESTAMP_COLUMN], unit='s')
    logging.info(f"REAS :: UserAnalysis :: <reformat_dates completed")
    return df


class UserAnalysis:
    def __init__(self):
        self.UserAnalysedDF = pd.DataFrame()
        self.columnDescriptionMap = None
        self.BinnedDF = pd.DataFrame()
        self.CategoricalColumnsList = []
        self.NumericColumnsList = []



import pandas as pd
import logging
import traceback
from collections import defaultdict

from src.PurchaseAnalytics.reas.recommendation.utils import Constants


def getUserByPatterns(userByProducts, encodedPattern):
    try:
        logging.info("REAS :: Reference Customer Extractor  :: <GetUser By Pattern initiated>  ")
        encodedPatternDict = encodedPattern.set_index(Constants.PATTERN_CODE_COLUMN)[Constants.PATTERN_COLUMN].to_dict()
        userByPatternDict = defaultdict(list)
        for key, value in encodedPatternDict.items():
            subset_wanted = set(value)
            df = userByProducts[userByProducts[Constants.FPGROWTH_PRODUCT_COLUMN].apply(subset_wanted.issubset)]
            if not df.empty:
                for index, row in df.iterrows():
                    updatedKey = row[Constants.USER_ID_COLUMN]
                    userByPatternDict[updatedKey].append(key)
        userBypatternSeries = pd.Series(userByPatternDict)
        userBypatternDF = pd.DataFrame(userBypatternSeries).reset_index()
        userBypatternDF.columns = [Constants.USER_ID_COLUMN, Constants.PATTERN_LIST_COLUMN]
        logging.info("REAS :: Reference Customer Extractor  :: <GetUser By Pattern Completed>  ")
        return userBypatternDF
    except Exception as e:
        logging.exception(f"REAS :: Reference Customer Extractor :: Exception occurred while getUserByPatterns :: {e}")
        logging.info(traceback.print_exc())



def groupbyPattern(userByProducts, encodedPattern, userAnalysed):
    try:
        logging.info("REAS :: Reference Customer Extractor  :: <GropuByPattern initiated>  ")
        userbyProductsDF = getUserByPatterns(userByProducts, encodedPattern)
        if userAnalysed is not None and not userAnalysed.empty:
            joinedDF = pd.merge(userbyProductsDF, userAnalysed, on=Constants.USER_ID_COLUMN)
            joinedDF[Constants.PATTERN_CODE_COLUMN] = joinedDF[Constants.PATTERN_LIST_COLUMN]
            joinedExplodedDF = joinedDF.explode(Constants.PATTERN_CODE_COLUMN)
            countDS = joinedExplodedDF.groupby(Constants.PATTERN_CODE_COLUMN)[Constants.USER_ID_COLUMN].agg(
                [Constants.COUNT_COLUMN]).reset_index()
            countDS.rename(columns={Constants.COUNT_COLUMN: Constants.FREQUENCY_COLUMN}, inplace=True)
            joinedExplodedDF = pd.merge(joinedExplodedDF, countDS, on=Constants.PATTERN_CODE_COLUMN)
            joinedExplodedDF = joinedExplodedDF.sort_values([Constants.LONGEVITY_COLUMN], ascending=False)
            renamed_columns = {Constants.USER_ID_COLUMN: Constants.USER_LIST_COLUMN,
                               Constants.LONGEVITY_COLUMN: Constants.LONGEVITY_LIST_COLUMN}

            joinedExplodedDF = joinedExplodedDF.groupby([Constants.PATTERN_CODE_COLUMN, Constants.CLUSTER_ID_COLUMN]).agg({
                Constants.USER_ID_COLUMN: lambda x: list(x), Constants.LONGEVITY_COLUMN: lambda x: list(x),
                Constants.FREQUENCY_COLUMN: 'first'}).reset_index()
            logging.info(f"REAS :: Reference Customer Extractor :: joinedExplodedDF - columns 1 - {joinedExplodedDF.columns}")
            joinedExplodedDF.rename(columns=renamed_columns, inplace=True)
            logging.info(f"REAS :: Reference Customer Extractor :: joinedExplodedDF - columns 2 - {joinedExplodedDF.columns}")
            joinedExplodedDF = joinedExplodedDF.groupby([Constants.PATTERN_CODE_COLUMN]).agg({
                Constants.USER_LIST_COLUMN: lambda x: list(x), Constants.LONGEVITY_LIST_COLUMN: lambda x: list(x),
                Constants.FREQUENCY_COLUMN: 'first'}).reset_index()
            encodedJoinedPatternDF = pd.merge(encodedPattern, joinedExplodedDF, on=Constants.PATTERN_CODE_COLUMN).drop(
                Constants.PATTERN_CODE_COLUMN, axis=1)
            encodedJoinedPatternDF[Constants.PRODUCT_ID_COLUMN] = encodedPattern[Constants.PATTERN_COLUMN]
            encodedSequenceExplodeDF = encodedJoinedPatternDF.explode(Constants.PRODUCT_ID_COLUMN)
            encodedSequenceExplodeDF = encodedSequenceExplodeDF.sort_values([Constants.FREQUENCY_COLUMN], ascending=False)
            groupedDS = encodedSequenceExplodeDF.groupby(Constants.PRODUCT_ID_COLUMN).agg(
                {Constants.PATTERN_COLUMN: lambda x: list(x), Constants.USER_LIST_COLUMN: lambda x: list(x),
                 Constants.LONGEVITY_LIST_COLUMN: lambda x: list(x)}).rename(
                columns={Constants.PATTERN_COLUMN: Constants.PATTERN_LIST_COLUMN}).reset_index()
            logging.info("REAS :: Reference Customer Extractor  :: <GropuByPattern Completed>  ")

            return groupedDS
    except Exception as e:
        logging.exception(f"REAS :: Reference Customer Extractor :: Exception occurred while GropuByPattern :: {e}")
        logging.info(traceback.print_exc())


def groupBySequence(productsByUserDF, resultAsDF, userAnalysisObjDF):
    try:
        logging.info("REAS :: Reference Customer Extractor  :: <GroupBy Sequence  Initiated>")
        encodedSequenceDF = updateMapSequence(resultAsDF)
        productsByUserDF = getUserBySequences(productsByUserDF, encodedSequenceDF)
        # productsByUserDF = productsByUserDF[productsByUserDF[Constants.PATTERN_LIST_COLUMN].map(len) > 0] # not needed
        userAnalysedDFNB = userAnalysisObjDF
        if not userAnalysedDFNB.empty:
            joinedDF = userAnalysedDFNB.merge(productsByUserDF ,on=Constants.USER_ID_COLUMN,how='left')
        else:
            joinedDF = productsByUserDF
            joinedDF[Constants.LONGEVITY_COLUMN] = Constants.IDENTICAL_LONGEVITY_VALUE
            joinedDF[Constants.CLUSTER_ID_COLUMN] = Constants.IDENTICAL_CLUSTER_VALUE
        joinedDF = joinedDF.sort_values(by=Constants.LONGEVITY_COLUMN, ascending=False)
        joinedDF[Constants.PATTERN_CODE_COLUMN] = joinedDF[Constants.PATTERN_LIST_COLUMN]
        patternsByUsers = joinedDF.explode(Constants.PATTERN_CODE_COLUMN)
        patternsByUsers = patternsByUsers.groupby([Constants.PATTERN_CODE_COLUMN, Constants.CLUSTER_ID_COLUMN]).agg({Constants.USER_ID_COLUMN: lambda x: list(x),Constants.LONGEVITY_COLUMN: lambda x: list(x)})
        renamed_columns = {Constants.USER_ID_COLUMN: Constants.USER_LIST_COLUMN,Constants.LONGEVITY_COLUMN: Constants.LONGEVITY_LIST_COLUMN}
        patternsByUsers.rename(columns=renamed_columns,inplace=True)
        patternsByUsers = patternsByUsers.groupby([Constants.PATTERN_CODE_COLUMN]).agg({Constants.USER_LIST_COLUMN: lambda x: list(x),Constants.LONGEVITY_LIST_COLUMN: lambda x: list(x)}).reset_index()
        patternsByUsers = pd.merge(patternsByUsers, encodedSequenceDF, on = Constants.PATTERN_CODE_COLUMN).drop(Constants.PATTERN_CODE_COLUMN, axis=1)
        patternsByUsers = patternsByUsers.sort_values(by=Constants.FREQUENCY_COLUMN, ascending = False).drop(Constants.FREQUENCY_COLUMN, axis=1)
        logging.info("REAS :: Reference Customer Extractor  :: <GroupBy Sequence  Completed>")
        return patternsByUsers
    except Exception as e:
        logging.exception(f"REAS :: Reference Customer Extractor :: Exception occurred while GroupBy Sequence :: {e}")
        logging.info(traceback.print_exc())



def updateMapSequence(resultAsDF):
    logging.info("REAS :: Reference Customer Extractor  :: <Update Map Sequence inititated>")
    resultAsDF[Constants.PATTERN_CODE_COLUMN] = [i for i in range(resultAsDF.shape[0])]
    resultAsDF =resultAsDF.rename(columns={Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN: Constants.PATTERN_COLUMN})
    logging.info("REAS :: Reference Customer Extractor  :: <Update Map Sequence Completed>")
    return resultAsDF


def getUserBySequences(productsByUser, encodedSequence):
    try:
        logging.info("REAS :: Reference Customer Extractor :: <UserBySequence inititated>")
        encodedPatternDictNB = encodedSequence.set_index(Constants.PATTERN_CODE_COLUMN)[Constants.PATTERN_COLUMN].to_dict()
        userBypatternDictNB = defaultdict(list)

        logging.info("REAS :: Reference Customer Extractor :: iteration started")
        for key, value in encodedPatternDictNB.items():
            subset_wantedNB = set(value)
            df = productsByUser[productsByUser[Constants.PRODUCT_ID_COLUMN].apply(subset_wantedNB.issubset)]
            if not df.empty:
                for index, row in df.iterrows():
                    updatedKeyNB = row[Constants.USER_ID_COLUMN]
                    userBypatternDictNB[updatedKeyNB].append(key)
        logging.info("REAS :: Reference Customer Extractor :: iteration ended")
        logging.info("REAS :: Reference Customer Extractor  ::second part started")
        userByPatternSeriesNB = pd.Series(userBypatternDictNB)
        userBYPatternDFNB = pd.DataFrame(userByPatternSeriesNB).reset_index()
        logging.info("REAS :: Reference Customer Extractor  ::second part ended")
        userBYPatternDFNB.columns = [Constants.USER_ID_COLUMN, Constants.PATTERN_LIST_COLUMN]
        logging.info("REAS :: Reference Customer Extractor :: <UserBySequence completed>")
        return userBYPatternDFNB
    except Exception as e:
        logging.exception(f"REAS :: Reference Customer Extractor :: Exception while  getting UserBySequence :: {e}")
        logging.info(traceback.print_exc())



import math
import time
import traceback
import numpy as np
import pandas as pd
from math import ceil
import logging as log
from scipy.stats import variation
from datetime import date, datetime, timedelta

from src.PurchaseAnalytics.reas.recommendation.utils import Constants


pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)


def find_1d_clusters(points):
    clusters = []
    eps = ceil(min(points) * 0.1)
    points_sorted = sorted(points)
    curr_point = points_sorted[0]
    curr_cluster = [curr_point]
    for point in points_sorted[1:]:
        if point <= curr_point + eps:
            curr_cluster.append(point)
        else:
            clusters.append(curr_cluster)
            curr_cluster = [point]
        curr_point = point
    clusters.append(curr_cluster)
    return clusters


def is_sequence(points):
    count_of_cycle_components = []
    c = find_1d_clusters(points)
    flag = False
    if len(c) >= 2:
        for i in c:
            if len(i) >= 2:
                flag = True
            else:
                flag = False
    if flag:
        for i in c:
            count_of_cycle_components.append(len(i))
        if variation(count_of_cycle_components, axis=0) < 0.1:
            return 1
        else:
            return 0
    else:
        return -1


def getIntervalList(timestampList):
    intervalList = []
    for i in range(len(timestampList) - 1):
        intervalList.append(abs(timestampList[i].date() - timestampList[i + 1].date()).days)
    return intervalList


def sequentialPurchase(timestampList):
    intervalList = getIntervalList(timestampList)
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    cyclePeriod = findPeriod(intervalList)
    nextInterval = processNextInterval_days(intervalList, cyclePeriod)
    if nextInterval != 0:
        nextDate = last_date + timedelta(days=nextInterval)
        rebuyTime = int(datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp()) * 1000
        howlong = int(datetime(timestampList[0].year, timestampList[0].month, timestampList[0].day, 0, 0,
                               0).timestamp()) * 1000
        return [rebuyTime, Constants.REBUY_STATIC_KEY_FORMAT + "19",
                str(intervalList[:cyclePeriod]) + Constants.REBUY_NUMBER_KEY, len(timestampList), howlong]


def findPeriod(timeseries):
    autoCorrMap = {}
    min_key = 0
    for periodIndex in range(1, ((len(timeseries) // 2) + 1)):
        diff = 0
        i = 0
        for j in range(periodIndex, len(timeseries)):
            diff += math.pow((timeseries[j] - timeseries[i]), 2)
            i += 1
        diff = math.sqrt(diff)
        autoCorrMap[periodIndex] = diff
        if diff == 0:
            break
    min_value = autoCorrMap[list(autoCorrMap.keys())[0]]
    for key, value in autoCorrMap.items():
        if value < min_value:
            min_value = value
            min_key = key
    return min_key


def processNextInterval_days(interval, period):
    if period == 0:
        return np.NAN
    end_index = len(interval) % period
    values = []
    for i in interval[end_index::period]:
        values.append(i)
    try:
        result = sum(values) / len(values)
    except ZeroDivisionError:
        result = np.nan

    return result
    

def perfectPattern(timestamp_list, interval_list):
    mean_interval = int(ceil(sum(interval_list) / len(interval_list)))
    last_date = date(timestamp_list[-1].year, timestamp_list[-1].month, timestamp_list[-1].day)
    nextDate = last_date + timedelta(days=mean_interval)
    rebuyTime = int(datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp()) * 1000
    howlong = int(datetime(timestamp_list[0].year, timestamp_list[0].month, timestamp_list[0].day, 0, 0,
                           0).timestamp()) * 1000
    return [rebuyTime, Constants.REBUY_STATIC_KEY_FORMAT + "9", str(mean_interval) + Constants.REBUY_NUMBER_KEY,
            len(timestamp_list), howlong]


def find_repeat(timestamp_list):
    if timestamp_list != [] and timestamp_list is not None and len(timestamp_list) >= 2:
        interval_list = getIntervalList(timestamp_list)
        if len(interval_list) >= 4:
            flag = is_sequence(interval_list)
            if flag == 1 or flag == 0:
                return sequentialPurchase(timestamp_list)
        if variation(interval_list, axis=0) <= 0.2:
            return perfectPattern(timestamp_list, interval_list)
        else:
            if len(interval_list) > 3:
                return perfectPattern(timestamp_list, interval_list[-3:])
            return perfectPattern(timestamp_list, interval_list)
    else:
        return np.NAN


def split_list(row):
    return pd.Series(row)


def rebuyLimitList(inputDF):
    inputDF_dict = inputDF.to_dict(Constants.RECORDS)
    finalDF = []
    for row in inputDF_dict:
        finalDF.append([row[Constants.REBUY_USER_COLUMN], row[Constants.REBUY_PRODUCT_COLUMN][:3],
                        row[Constants.REBUY_NEXT_BUY_TIME_COLUMN][:3], row[Constants.REBUY_STATIC_KEY][:3],
                        row[Constants.REBUY_DYNAMIC_KEY][:3], row[Constants.COUNT][:3],
                        row[Constants.REBUY_HOW_LONG_COLUMN][:3]])
    df = pd.DataFrame(finalDF,
                      columns=[Constants.REBUY_USER_COLUMN, Constants.PRODUCT_LIST_COLUMN,
                               Constants.NEXT_BUY_LIST_COULUMN,
                               Constants.REBUY_STATIC_KEY,
                               Constants.REBUY_DYNAMIC_KEY, Constants.COUNT, Constants.REBUY_HOW_LONG_COLUMN])
    return df


def rebuyRecommendationTrain(df: pd.DataFrame, uniqueID, holidays, model=None, global_repeat=False):
    modelStartTime = time.time()
    log.info(
        f"REAS :: RebuyRecommendation LOGGER ::Model started for {uniqueID} ::started time is {modelStartTime} ")

    if df.empty or df is None:
        log.info("REAS :: RebuyRecommendation Logger :: RE_BUY : " + str(
            uniqueID) + " : <Transaction Dataset is null or empty>")
        return pd.DataFrame()
    try:
        log.info("REAS :: RebuyRecommendation Logger :: RE_BUY : Length of InputDF " + str(len(df)))
        final_result = df.groupby(by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN])[
            Constants.TIMESTAMP_COLUMN].apply(list).reset_index(name=Constants.TIMESTAMP_COLUMN)
        final_result = final_result[final_result[Constants.TIMESTAMP_COLUMN].apply(lambda x: len(x) > 1)]

        if final_result.empty or final_result is None:
            log.info("REAS :: RebuyRecommendation Logger :: RE_BUY : " + str(
                uniqueID) + " : <Preprocessed Dataset is null or empty>")
            return pd.DataFrame()

        final_result[Constants.TIMESTAMP_COLUMN] = final_result[Constants.TIMESTAMP_COLUMN].apply(
            lambda x: find_repeat(x))
        final_result.rename(columns={Constants.PRODUCT_ID_COLUMN: Constants.REBUY_PRODUCT_COLUMN,
                                     Constants.TIMESTAMP_COLUMN: Constants.REBUY_NEXT_BUY_TIME_COLUMN},
                            inplace=True)
        final_result.dropna(inplace=True)
        new_columns = final_result[Constants.REBUY_NEXT_BUY_TIME_COLUMN].apply(split_list)
        final_result = pd.concat([final_result, new_columns], axis=1)
        final_result.drop(Constants.REBUY_NEXT_BUY_TIME_COLUMN, axis=1, inplace=True)
        final_result.rename(
            columns={Constants.USER_ID_COLUMN: Constants.REBUY_USER_COLUMN, 0: Constants.REBUY_NEXT_BUY_TIME_COLUMN,
                     1: Constants.REBUY_STATIC_KEY, 2: Constants.REBUY_DYNAMIC_KEY, 3: Constants.COUNT,
                     4: Constants.REBUY_HOW_LONG_COLUMN},
            inplace=True)
        final_result = final_result.sort_values(by=[Constants.REBUY_NEXT_BUY_TIME_COLUMN])
        result_count = len(final_result)
        final_result = final_result.groupby(by=[Constants.REBUY_USER_COLUMN]).agg({
            Constants.REBUY_PRODUCT_COLUMN: list,
            Constants.REBUY_NEXT_BUY_TIME_COLUMN: list,
            Constants.REBUY_STATIC_KEY: list,
            Constants.REBUY_DYNAMIC_KEY: list,
            Constants.COUNT: list,
            Constants.REBUY_HOW_LONG_COLUMN: list
        }).reset_index()
        final_result = rebuyLimitList(final_result)
        modelEndTime = time.time()
        log.info(
            f"REAS :: RebuyRecommendation LOGGER :: Model :: Training Successful, Total time taken :: {modelEndTime - modelStartTime} , with Repeat Results Count :: {result_count}")
        log.info(
            f"REAS :: RebuyRecommendation LOGGER :: Model :: Training Successful Repeat final result :: {final_result.to_string()}")
        return final_result
    except Exception as e:
        log.exception(f"REAS :: RebuyRecommendation :: Exception occurred while Training :: {e}")
        log.info(traceback.print_exc())
        return pd.DataFrame()


# l = [["ega", "iphone", "2023-04-01"], ["ega", "iphone", "2023-04-3"], ["ega", "iphone", "2023-04-09"],
#      ["ega", "iphone", "2023-04-11"], ["ega", "iphone", "2023-04-17"], ["ega", "iphone", "2023-04-19"],
#      ["ega", "iphone", "2023-04-25"], ["ega", "iphone", "2023-04-27 "],
#      ["ega", "iphone1", "2023-04-01"],
#      ["ega", "iphone1", "2023-04-3"],
#      ["ega", "iphone1", "2023-04-05"],
#      ["ega", "iphone1", "2023-04-7"], ["ega", "iphone1", "2023-04-9"],
#      ["ega", "iphone12", "2023-04-01"], ["ega", "iphone12", "2023-04-3"],
#      ["ega", "iphone12", "2023-04-05"],
#      ["ega", "iphone12", "2023-04-7"], ["ega", "iphone12", "2023-04-9"]]
# inputDF = pd.DataFrame(l, columns=["USERCOLUMN", "PRODUCTCOLUMN", "CLOSINGDATE"])
# inputDF["CLOSINGDATE"] = pd.to_datetime(inputDF["CLOSINGDATE"])
# inputDF.rename(columns={"USERCOLUMN": Constants.USER_ID_COLUMN, "PRODUCTCOLUMN": Constants.PRODUCT_ID_COLUMN,
#                         "CLOSINGDATE": Constants.TIMESTAMP_COLUMN}, inplace=True)
# r = rebuyRecommendationTrain(inputDF, 4456745678, "6,7")
# print(r)

import datetime
import time
from datetime import datetime as dt
import logging
from datetime import date
from math import ceil
import random

import numpy as np
import pandas as pd
from scipy.stats import variation

from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat import Constants
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat.Sequential_pattern import getIntervalList, \
    sequentialPurchase
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat.rebuy_hourly import repeat_hourly
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat.sequence_verification import is_sequence

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)


def perfectPattern(timestamp_list, interval_list):
    mean_interval = ceil(sum(interval_list) / len(interval_list))
    last_date = date(timestamp_list[-1].year, timestamp_list[-1].month, timestamp_list[-1].day)
    nextDate = last_date + datetime.timedelta(days=mean_interval)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    return rebuyTime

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


def rebuyRecommendationTrain(df):
    logging.info("REAS :: WorkDrive :: Repeat :: <initiated>")
    repeat_days_result = df.groupby(by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN])[Constants.TIMESTAMP_COLUMN].apply(list).reset_index(name=Constants.TIMESTAMP_COLUMN)
    repeat_days_result[Constants.TIMESTAMP_COLUMN] = repeat_days_result[Constants.TIMESTAMP_COLUMN].apply(lambda x: find_repeat(x))
    repeat_hourly_result = repeat_hourly(df)
    final_result = pd.merge(repeat_hourly_result, repeat_days_result, on=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN],
                            how="right")
    final_result.rename(columns={Constants.PRODUCT_ID_COLUMN: "product", Constants.TIMESTAMP_COLUMN: "nextBuyTime"}, inplace=True)
    final_result.dropna(inplace=True)
    final_result["nextBuyTime"] = final_result["nextBuyTime"].astype(int)
    logging.info("REAS :: WorkDrive :: Repeat :: <completed>")
    return final_result

# l = []
# for k in range(100):
#     for i in range(1):
#         l.append(["Ega"+str(k), "File", dt(2023, 8, 10, 2, random.randint(2, 3), 30)])
#     for i in range(1):
#         l.append(["Ega"+str(k), "File", dt(2023, 8, 12, 2, random.randint(2, 3), 30)])
#     for i in range(1):
#         l.append(["Ega"+str(k), "File", dt(2023, 8, 16, 2, random.randint(2, 3), 30)])
#     for i in range(1):
#         l.append(["Ega"+str(k), "File", dt(2023, 8, 18, 16, random.randint(18, 20), 30)])
#     for i in range(1):
#         l.append(["Ega"+str(k), "File", dt(2023, 8, 22, 16, random.randint(18, 20), 30)])
# for k in range(100):
#     for i in range(1):
#         l.append(["josh", "File", dt(2023, 8, 11, 22, random.randint(18, 20), 30)])
#     for i in range(1):
#         l.append(["josh", "File", dt(2023, 8, 13, 22, random.randint(18, 20), 30)])
#     for i in range(1):
#         l.append(["josh", "File", dt(2023, 8, 15, 22, random.randint(18, 20), 30)])
#     for i in range(1):
#         l.append(["josh", "File", dt(2023, 8, 17, 22, random.randint(2, 3), 30)])
#     for i in range(1):
#         l.append(["josh", "File", dt(2023, 8, 19, 22, random.randint(2, 3), 30)])
#
#
# for i in range(1):
#     l.append(["josh1", "File", dt(2023, 8, 11, 8, random.randint(2, 3), 30)])
# for i in range(1):
#     l.append(["josh1", "File", dt(2025, 8, 11, 8, random.randint(2, 3), 30)])
# for i in range(1):
#     l.append(["josh1", "File", dt(2028, 8, 11, 22, random.randint(2, 3), 30)])
# for i in range(1):
#     l.append(["josh1", "File", dt(2030, 8, 11, 22, random.randint(2, 3), 30)])
# for i in range(1):
#     l.append(["josh1", "File", dt(2033, 8, 11, 22, random.randint(2, 3), 30)])

# df = pd.DataFrame(l, columns=["user", "file", "Timestamp"])
# start = time.time()
# print(rebuyRecommendationTrain(df))
# end = time.time()
# print(end-start)

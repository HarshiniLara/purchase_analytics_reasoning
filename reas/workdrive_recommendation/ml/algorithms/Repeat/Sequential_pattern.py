import math
from datetime import date, datetime
import datetime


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
        nextDate = last_date + datetime.timedelta(days=nextInterval)
        rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
        return rebuyTime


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
    end_index = len(interval) % period
    values = []
    for i in interval[end_index::period]:
        values.append(i)
    return sum(values) / len(values)

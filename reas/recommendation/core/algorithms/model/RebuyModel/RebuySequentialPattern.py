import math
from datetime import date, datetime
import datetime

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyRandomPattern import randomPurchase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()


def getIntervalList(timestampList):
    intervalList = []
    for i in range(len(timestampList) - 1):
        intervalList.append(abs(timestampList[i] - timestampList[i + 1]).days)
    return intervalList


def getMode(input_list):
    if not input_list:
        return None
    output_dict = {}
    input_dict = {}
    for i in input_list:
        input_dict[i] = input_list.count(i)
    max_value = 0
    for key, value in input_dict.items():
        if value > max_value:
            max_value = value
            max_key = key
    output_dict[max_key] = max_value
    return output_dict


def sequentialPurchase(userId, productId, intervalList, timestampList, dayList, dayOfWeekList, nWeekDayList,
                       remNoOfDaysList, remNoOfWeekDaysList, weekOfMonthList, holidays):
    log.info("REAS :: RebuySequentialPattern Logger :: RE_BUY : <Seasonal purchase>")
    log.info("REAS :: RebuySequentialPattern Logger :: RE_BUY : <Getting interval list>")
    intervalList = getIntervalList(timestampList)
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    log.info("REAS :: RebuySequentialPattern Logger :: RE_BUY : <Converting interval list to time series>")
    timeseries = convertToTimeseries(intervalList)
    log.info("REAS :: RebuySequentialPattern Logger :: RE_BUY : <Finding period>")
    cyclePeriod = findPeriod(timeseries)
    log.info("REAS :: RebuySequentialPattern Logger :: RE_BUY : <Processing next interval>")
    nextInterval = processNextInterval(timeseries, cyclePeriod)
    if nextInterval == 0:
        return randomPurchase(userId, productId, timestampList, intervalList, dayList, dayOfWeekList, nWeekDayList,
                              remNoOfDaysList, remNoOfWeekDaysList, weekOfMonthList, holidays)
    nextDate = last_date + datetime.timedelta(days=nextInterval)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "19",
            str(getCycle(timeseries, cyclePeriod)) + Constants.REBUY_NUMBER_KEY]


def convertToTimeseries(intervals):
    timeseries = [1]
    for interval in intervals:
        if interval <= 0:
            interval = 1
        for i in range(interval):
            timeseries.append(0)
        timeseries.append(1)
    return timeseries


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


def processNextInterval(timeseries, cyclePeriod):
    for i in range(cyclePeriod, 0, -1):
        pos = len(timeseries) - i
        possibility = []
        while pos > 0:
            possibility.append(timeseries[pos])
            pos -= cyclePeriod
        if len(getMode(possibility)) != 0:
            if list(getMode(possibility).keys())[0] == 1:
                return cyclePeriod - i
    return 0


def getNextInterval(intervals):
    timeseries = convertToTimeseries(intervals)
    cyclePeriod = findPeriod(timeseries)
    return processNextInterval(timeseries, cyclePeriod)


def getCycle(timeSeries, period):
    append_count = 0
    curr = 0
    i = 0
    while timeSeries[i] == 0:
        curr += 1
        i += 1
    cycle = []
    for j in range(curr, period):
        if timeSeries[i] == 1 and i != curr:
            cycle.append(append_count)
            append_count = 1
        else:
            append_count += 1
    cycle.append(append_count + curr)
    return cycle

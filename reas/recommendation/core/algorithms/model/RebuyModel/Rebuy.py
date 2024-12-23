import pandas
import pandas as pd
from datetime import date
import datetime
import statistics
import math
# from statistics import mode
from dateutil.relativedelta import relativedelta

from math import ceil

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants


def mode(arr):
    if not arr:
        return None
    else:
        return max(set(arr), key=arr.count)


def getNextInterval(intervals):
    timeseries = convertToTimeseries(intervals)
    cyclePeriod = findPeriod(timeseries)
    return processNextInterval(timeseries, cyclePeriod)


def processNextInterval(timeseries, cyclePeriod):
    for i in range(cyclePeriod, 0, -1):
        pos = len(timeseries) - i
        possibility = []
        while pos > 0:
            possibility.append(timeseries[pos])
            pos -= cyclePeriod
        if len(getMode(possibility)) != 0:
            if list(getMode(possibility).keys())[0] == 1:
                return cyclePeriod - i + 1
    return 0


def convertToTimeseries(intervals):
    timeseries = [1]
    for interval in intervals:
        if interval <= 0:
            interval = 0
        for i in range(interval - 1):
            timeseries.append(0)
        timeseries.append(1)
    return timeseries


def findPeriod(timeseries):
    autoCorrMap = {}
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
    min_value = 999999999999
    for key, value in autoCorrMap.items():
        if value < min_value:
            min_value = value
            min_key = key
    return min_key


def week_of_month(dt):
    first_day = dt.replace(day=1)
    dom = dt.day
    adjusted_dom = dom + first_day.weekday() + 1
    return int(ceil(adjusted_dom / 7.0))


def last_day_of_month(any_day):
    next_month = any_day.replace(day=28) + datetime.timedelta(days=4)
    return (next_month - datetime.timedelta(days=next_month.day)).day


def initialBusyDayCount(purchaseDate, holidays):
    numberOfDays = 0
    purchaseDate = date(int(purchaseDate.year), int(purchaseDate.month), int(purchaseDate.day))
    startDate = date(purchaseDate.year, purchaseDate.month, 1)
    while startDate <= purchaseDate:
        if startDate.weekday() + 1 not in holidays:
            numberOfDays += 1
        startDate += datetime.timedelta(days=1)
    return numberOfDays


def remainingBusyDayCount(purchaseDate, holidays):
    numberOfDays = 0
    endDate = date(purchaseDate.year, purchaseDate.month, last_day_of_month(purchaseDate))
    purchaseDate = date(purchaseDate.year, purchaseDate.month, purchaseDate.day)
    while purchaseDate <= endDate:
        if purchaseDate.weekday() + 1 not in holidays:
            numberOfDays += 1
        purchaseDate += datetime.timedelta(days=1)
    return numberOfDays


def remainingWeeksCount(purchaseDate):
    purchaseDate = date(purchaseDate.year, purchaseDate.month, purchaseDate.day)
    return abs((date(purchaseDate.year, purchaseDate.month, last_day_of_month(purchaseDate)) - purchaseDate).days) // 7


def monthDifference(purchaseDate, nextPurchaseDate):
    purchaseDate = date(purchaseDate.year, purchaseDate.month, purchaseDate.day)
    nextPurchaseDate = date(nextPurchaseDate.year, nextPurchaseDate.month, nextPurchaseDate.day)
    return (nextPurchaseDate.year - purchaseDate.year) * 12 + (nextPurchaseDate.month - purchaseDate.month)


def getWorkingDays(inputDF: pd.DataFrame):
    inputDF[Constants.NUMBER_OF_WEEKDAYS] = inputDF.apply(
        lambda row: initialBusyDayCount((row[Constants.TIMESTAMP_COLUMN]), (row[Constants.REBUY_HOLIDAYS])), axis=1)
    inputDF[Constants.REMAINING_NUMBER_OF_WEEKDAYS] = inputDF.apply(
        lambda row: remainingBusyDayCount(row[Constants.TIMESTAMP_COLUMN], row[Constants.REBUY_HOLIDAYS]), axis=1)
    inputDF[Constants.REMAINING_NUMBER_OF_WEEKS] = inputDF.apply(
        lambda row: remainingWeeksCount(row[Constants.TIMESTAMP_COLUMN]), axis=1)
    inputDF[Constants.MONTHS_DIFFERENCE] = inputDF.apply(
        lambda row: monthDifference(row[Constants.TIMESTAMP_COLUMN], row[Constants.REBUY_NEXT_PURCHASE_COLUMN]), axis=1)
    return inputDF


def getIntervalList(timestampList):
    intervalList = []
    for i in range(len(timestampList) - 1):
        intervalList.append(abs(timestampList[i] - timestampList[i + 1]).days)
    return intervalList


def calculatePeriodicityList(intervals, interval):
    zeroCrossing = []
    index, sum_interval, diff = 0, 0, 0
    for i in range(len(intervals) - 1, -1, -1):
        if intervals[i] == interval:
            for j in range(i, 0, -1):
                diff = intervals[j] - intervals[j - 1]
                if diff == 0:
                    index += 1
                    continue
                sum_interval += diff
                index += 1
                if sum_interval == 0:
                    zeroCrossing.append(index)
                    index = 0
                    continue
            zeroCrossing.append(index + 1)
            break
    return zeroCrossing


def getPeriodicityList(intervals):
    periodicityLists = {}
    intervalsArray = []
    for i in intervals:
        if i not in intervalsArray:
            intervalsArray.append(i)
    count = 0
    for i in range(len(intervalsArray) - 1, 0, -1):
        periodicityLists[intervalsArray[i]] = calculatePeriodicityList(intervals, intervalsArray[i])
        count += 1
        if count == 3:
            break
    return periodicityLists


def getPeriodicity(intervalList):
    periodicityIndex = []
    periodicityLists = getPeriodicityList(intervalList)
    maxList = []
    flag = False

    for key in periodicityLists.keys():
        max_periodicity = max(list(periodicityLists[key]))
        maxList.append(max_periodicity)
        count = list(periodicityLists[key]).count(max_periodicity)
        innerFlag = True
        if count > 1:
            for innerKey in periodicityLists.keys():
                if max_periodicity in periodicityLists[innerKey]:
                    innerFlag = False
                    break
        else:
            innerFlag = False
        if not flag:
            if innerFlag:
                flag = True

    periodicityIndex.append(1.0 if flag else 0.0)
    if maxList:
        periodicityIndex.append(statistics.pstdev(maxList))
    else:
        periodicityIndex.append(0)
    return periodicityIndex


def getUniqueIntervalsSD(userId, productId, intervalList, timestampList):
    result = {}
    for i in intervalList:
        if i in result.keys():
            result[i] = result[i] + 1
        else:
            result[i] = 1

    keyList = list(result.keys())
    valueList = list(result.values())
    countSD = statistics.pstdev(valueList)
    keyList = [0 if math.isnan(x) else x for x in keyList]
    intervalSD = statistics.pstdev(keyList)

    intervalList = getIntervalList(timestampList)
    periodicityIndex = getPeriodicity(intervalList)
    intervalList = list(filter((0).__ne__, intervalList))
    RebuyUniqueRatio = [userId, productId, countSD, intervalSD, periodicityIndex[0], periodicityIndex[1], intervalList]

    return RebuyUniqueRatio


def assign_cv_uniqueIntervalsDS(inputDF):
    inputDF_dict = inputDF.to_dict("records")
    cv_uniqueIntervalsDS_list = []
    for row in inputDF_dict:
        cv_uniqueIntervalsDS_list.append(
            getUniqueIntervalsSD(row[Constants.USER_ID_COLUMN], row[Constants.PRODUCT_ID_COLUMN],
                                 row[Constants.REBUY_INTERVAL_LIST_COLUMN], row[Constants.REBUY_TIMESTAMP_COLUMN]))
    df = pd.DataFrame(cv_uniqueIntervalsDS_list,
                      columns=["userId", "productId", "cv_uniqueIntervalsCount", "cv_uniqueIntervals",
                               "checkPeriodicity", "sd_periodicity", "intervalList"])
    return df


def getMaxKey(hashmap):
    maximum_value = 0
    for key, value in hashmap.items():
        if value > maximum_value:
            maximum_value = value
            maxKey = key
    return maxKey


def week_of_month(day):
    if day.day % 7 != 0 or day.day < 7:
        return int((day.day / 7) + 1)
    else:
        return int(day.day / 7)


def getLastNDay(Date, day):
    t = date(Date.year, Date.month, Date.day)
    endDate = date(t.year, t.month, last_day_of_month(t))
    startDate = date(t.year, t.month, 1)

    while endDate > startDate:
        if endDate.weekday() + 1 == day:
            break
        endDate = endDate - datetime.timedelta(days=1)
    return endDate


def busyDayCount(startDate: date, endDate: date, holidays):
    numberOfDays = 0
    endDate = date(endDate.year, endDate.month, endDate.day)
    startDate = date(startDate.year, startDate.month, startDate.day)
    while startDate <= endDate:
        if startDate.weekday() + 1 not in holidays:
            numberOfDays += 1
        startDate += datetime.timedelta(days=1)
    return numberOfDays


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


def getMostlyOcc(nthWeekDay, noOfWeekDaysRem):
    nthWeekDayEntrySet = {}
    for i in nthWeekDay:
        nthWeekDayEntrySet[i] = nthWeekDay.count(i)
    noOfWeekDaysRemEntrySet = {}
    for j in noOfWeekDaysRem:
        noOfWeekDaysRemEntrySet[j] = noOfWeekDaysRem.count(j)
    workingDays = []
    if getMode(nthWeekDay) is None:
        maxNthWeekDay = 0
    else:
        maxNthWeekDay = list(getMode(nthWeekDay).values())[0]
    if getMode(noOfWeekDaysRem) is None:
        maxWeekDaysRem = 0
    else:
        maxWeekDaysRem = list(getMode(noOfWeekDaysRem).values())[0]
    for key, value in nthWeekDayEntrySet.items():
        if value == maxNthWeekDay or value == maxNthWeekDay - 1:
            workingDays.append(key)
    for key, value in noOfWeekDaysRemEntrySet.items():
        if value == maxWeekDaysRem or value == maxWeekDaysRem - 1:
            workingDays.append(key)
    return workingDays


def getPattern(anyList):
    n = len(anyList)
    LCSRe = [[0 for x in range(n + 1)]
             for y in range(n + 1)]

    res = []
    res_length = 0
    index = 0
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if (anyList[i - 1] == anyList[j - 1] and
                    LCSRe[i - 1][j - 1] < (j - i)):
                LCSRe[i][j] = LCSRe[i - 1][j - 1] + 1
                if LCSRe[i][j] > res_length:
                    res_length = LCSRe[i][j]
                    index = max(i, index)

            else:
                LCSRe[i][j] = 0
    if res_length > 0:
        for i in range(index - res_length + 1,
                       index + 1):
            res.append(anyList[i - 1])

    return res


def KMPSearch(pattern, List):
    patternSize = len(pattern)
    N = len(List)
    result = 0
    longestPrefSuf = [0] * patternSize
    patternIndex = 0
    computeLPSArray(pattern, patternSize, longestPrefSuf)
    listIndex = 0
    while (N - listIndex) >= (patternSize - patternIndex):
        if pattern[patternIndex] == List[listIndex]:
            listIndex += 1
            patternIndex += 1

        if patternIndex == patternSize:
            result += 1
            patternIndex = longestPrefSuf[patternIndex - 1]
        elif listIndex < N and pattern[patternIndex] != List[listIndex]:
            if patternIndex != 0:
                patternIndex = longestPrefSuf[patternIndex - 1]
            else:
                listIndex += 1
    return result


def computeLPSArray(pattern, patternSize, longestPrefSuf):
    length = 0
    longestPrefSuf[0]
    i = 1
    while i < patternSize:
        if pattern[i] == pattern[length]:
            length += 1
            longestPrefSuf[i] = length
            i += 1
        else:
            if length != 0:
                length = longestPrefSuf[length - 1]
            else:
                longestPrefSuf[i] = 0
                i += 1


def isPerfect(anyList, int_type):
    uniqueListOne = getPattern(anyList)
    uniqueListTwo = getPattern(uniqueListOne)
    uniqueList = []
    if not uniqueListOne:
        return uniqueList
    elif len(uniqueListTwo) == 0 or len(uniqueListTwo) == 1:
        uniqueList = uniqueListOne
    else:
        uniqueList = uniqueListOne
    max_occ = KMPSearch(uniqueList, anyList)
    index, count, patternSize = 0, 0, 0
    if not uniqueList:
        return uniqueList
    flag = False
    patternSize = len(uniqueList)
    if (patternSize * max_occ) < (len(anyList) / 2):
        max_occ = 0
    for i in range(len(anyList) - 1, -1):
        if anyList[i] in uniqueList:
            index = uniqueList.index(anyList[i])
            if (count + index) >= len(uniqueList):
                index = count + index - len(uniqueList)
            break
        else:
            count += 1
    if index >= len(uniqueList):
        index = len(uniqueList) - 1
    uniqueSet = {}
    for i in uniqueList:
        if i in uniqueSet.keys():
            uniqueSet[i] += 1
        else:
            uniqueSet[i] = 1
    entrySet = {}
    for i in anyList:
        if i in entrySet.keys():
            entrySet[i] += 1
        else:
            entrySet[i] = 1
    patternLength = len(uniqueList)
    if len(uniqueSet) != 1:
        uniqueList.extend(uniqueList)
        uniqueList.extend(uniqueList[0:index + 1])
    else:
        for i in entrySet.keys():
            if i == uniqueList[0] and entrySet[i] > ((len(anyList) / 2) + 1):
                flag = True
                uniqueList.extend(uniqueList)
                break
        if not flag:
            uniqueList.clear()
            return uniqueList
    uniqueList.append(patternLength)
    uniqueList.append(max_occ)
    return uniqueList


def calculateSeqPerfect(anyList):
    return getNextInterval(anyList)


def monthDiff(start_date, end_date):
    res = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month)
    return res


def most_common(List):
    if not List:
        return None
    return mode(List)


def getMonthlyDiff(timestampList):
    diffList = []
    if len(timestampList) == 0:
        return 0
    for i in range(len(timestampList) - 1):
        diffList.append(monthDiff(timestampList[i], timestampList[i + 1]))
    modeDiff = most_common(diffList)
    if not modeDiff:
        return 0
    else:
        return modeDiff


def getNextDate(timestampList, last_date):
    last_date = date(last_date.year, last_date.month, last_date.day)
    nextDate = last_date
    for i in range(len(timestampList) - 1):
        if last_date.month == timestampList[i].month:
            date_1 = date(timestampList[i].year, timestampList[i].month, timestampList[i].day)
            date_2 = date(timestampList[i + 1].year, timestampList[i + 1].month, timestampList[i + 1].day)
            nextDate = last_date + relativedelta(months=monthDiff(date_2, date_1))
    if nextDate == last_date:
        date_1 = date(timestampList[len(timestampList) - 1].year, timestampList[len(timestampList) - 1].month,
                      timestampList[len(timestampList) - 1].day)
        date_2 = date(timestampList[len(timestampList) - 2].year, timestampList[len(timestampList) - 2].month,
                      timestampList[len(timestampList) - 2].day)
        nextDate = last_date + relativedelta(months=monthDiff(date_2, date_1))
        if nextDate == last_date:
            nextDate += datetime.timedelta(days=abs(date_1.day - date_2.day))
    return nextDate


def processCyclicPerfect(cyclicList, prediction, timestampList, last_date):
    print("cyclic list",cyclicList,"prediction",prediction,"timestamplist",timestampList,"last_date",last_date)
    nextDate = last_date
    for i in range(1, len(cyclicList)):
        if cyclicList[i] == prediction:
            date_1 = date(timestampList[i - 1].year, timestampList[i - 1].month, timestampList[i - 1].day)
            date_2 = date(timestampList[i].year, timestampList[i].month, timestampList[i].day)
            nextDate = last_date + relativedelta(months=monthDiff(date_1, date_2))
            break
        if i == len(cyclicList) - 1:
            nextDate += datetime.timedelta(days=abs(timestampList[-1].day - timestampList[-2].day))
    return nextDate


def get_n_weekDay(n_weekDay, startDate, holidays):
    numberOfWeekDays = 0
    numberOfDays = 0
    endDate = date(startDate.year, startDate.month, last_day_of_month(startDate))
    while startDate < endDate:
        if startDate.weekday() + 1 not in holidays:
            numberOfWeekDays += 1
        startDate += datetime.timedelta(days=1)
        numberOfDays += 1
        if numberOfWeekDays == n_weekDay:
            break
    return numberOfDays


def getNoOfWeekDaysRem(n_weekDay, startDate, holidays):
    numberOfWeekDays = 0
    startDate = date(startDate.year, startDate.month, 1)
    endDate = date(startDate.year, startDate.month, last_day_of_month(startDate))
    while endDate > startDate:
        if endDate.weekday() + 1 not in holidays:
            numberOfWeekDays += 1
        if numberOfWeekDays == n_weekDay:
            break
        endDate += datetime.timedelta(days=-1)
    return endDate.day


def getNday(last_date, dayCount, dayOfWeek):
    startDate = date(last_date.year, last_date.month, 1)
    endDate = date(last_date.year, last_date.month, last_day_of_month(last_date))
    count = 0
    while startDate < endDate:
        if startDate.weekday() + 1 == dayOfWeek:
            count += 1
        if count == dayCount:
            break
        startDate += datetime.timedelta(days=1)
    return startDate


def rebuyLimitList(inputDF):
    inputDF_dict = inputDF.to_dict("records")
    finalDF = []
    for row in inputDF_dict:
        finalDF.append([row[Constants.REBUY_USER_COLUMN], row[Constants.REBUY_PRODUCT_COLUMN][:3],
                        row[Constants.REBUY_NEXT_BUY_TIME_COLUMN][:3], row[Constants.REBUY_STATIC_KEY][:3],
                        row[Constants.REBUY_DYNAMIC_KEY][:3], row[Constants.COUNT][:3],
                        row[Constants.REBUY_HOW_LONG_COLUMN][:3]])
    df = pandas.DataFrame(finalDF,
                          columns=["user", Constants.PRODUCT_LIST_COLUMN, Constants.NEXT_BUY_LIST_COULUMN,
                                   Constants.REBUY_STATIC_KEY,
                                   Constants.REBUY_DYNAMIC_KEY, Constants.COUNT, Constants.REBUY_HOW_LONG_COLUMN])
    return df

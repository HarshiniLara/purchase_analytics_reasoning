import datetime
from datetime import date
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.Rebuy import getLastNDay, busyDayCount, last_day_of_month, getMostlyOcc, isPerfect, getMode
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyCyclicPerfect import cyclicDayCase, cyclicNthWorkingDayCase, cyclicRemNoOfDaysCase, cyclicRemNoOfWeekDaysCase, \
    cyclicDayOfWeekCase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()

def week_of_month(day):
    if day % 7 != 0 or day < 7:
        return int((day / 7) + 1)
    else:
        return int(day / 7)


def commonIntervalCase(userId, productId, intervalList, timestampList):
    if len(getMode(intervalList)) == 0:
        modeInterval = 0
    else:
        modeInterval = list(getMode(intervalList).keys())[0]
    lastDateTimestamp = timestampList[-1]
    lastDate = date(lastDateTimestamp.year, lastDateTimestamp.month, lastDateTimestamp.day)
    log.info("REAS :: RebuyPerfectPattern Logger :: RE_BUY : <Perfect Purchase :: Common interval>")
    nextDate = lastDate + datetime.timedelta(days=modeInterval)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "9",
            str(modeInterval) + Constants.REBUY_NUMBER_KEY]


def getCyclicPerfect(dayList, dayOfWeekList, nWeekDayList, remNoOfDaysList, remNoOfWeekDaysList, weekOfMonthList,
                     productId, userId, timestampList, intervalList, holidays):
    log.info("REAS :: RebuyPerfectPattern Logger :: RE_BUY : <Checking for cyclic perfect cases>")
    log.info("REAS :: RebuyPerfectPattern Logger :: TransactionDetails :: "+str(userId)+" :: "+str(productId)+" :: "+str(timestampList)+" :: "+str(dayList)+" :: "+str(dayOfWeekList)+" :: "+str(weekOfMonthList)+" :: "+str(nWeekDayList)+" :: "+str(remNoOfDaysList)+" :: "+str(remNoOfWeekDaysList))
    dayList.clear()
    weekOfMonthList.clear()
    dayOfWeekList.clear()
    lastWeekList = []
    lastWeekListSec = []
    workingDays = []
    nWeekDayList.clear()
    remNoOfDaysList.clear()
    remNoOfWeekDaysList.clear()
    for i in timestampList:
        dayList.append(i.day)
        weekOfMonthList.append(week_of_month(i.day))
        dayOfWeekList.append(date(i.year, i.month, i.day).weekday()+1)
        if date(i.year, i.month, i.day) == getLastNDay(date(i.year, i.month, i.day),
                                                       date(i.year, i.month, i.day).weekday()+1):
            lastWeekList.append(10)
        else:
            lastDate = getLastNDay(date(i.year, i.month, i.day), date(i.year, i.month, i.day).weekday()+1)
            lastWeekList.append(week_of_month(lastDate.day) - week_of_month(i.day))
        if date(i.year, i.month, i.day) == getLastNDay(date(i.year, i.month, i.day),
                                                       date(i.year, i.month, i.day).weekday()+1
                                                       ):
            lastWeekListSec.append(10)
        else:
            lastWeekListSec.append(week_of_month(i.day))
        nWeekDayList.append(busyDayCount(date(i.year, i.month, 1), date(i.year, i.month, i.day), holidays))
        remNoOfDaysList.append(last_day_of_month(date(i.year, i.month, i.day)) - (i.day + 1))
        remNoOfWeekDaysList.append(busyDayCount(date(i.year, i.month, i.day),
                                                date(i.year, i.month, last_day_of_month(date(i.year, i.month, i.day))),
                                                holidays))
    uniqueWeekDays = getMostlyOcc(nWeekDayList, remNoOfWeekDaysList)
    for k in nWeekDayList:
        if k in uniqueWeekDays:
            workingDays.append(k)
        else:
            workingDays.append(50)
    maxValueList = [isPerfect(dayList, 1), isPerfect(nWeekDayList, 4), isPerfect(remNoOfDaysList, 5),
                    isPerfect(remNoOfWeekDaysList, 6), isPerfect(workingDays, 9), isPerfect(weekOfMonthList, 2),
                    isPerfect(lastWeekList, 7), isPerfect(lastWeekListSec, 8)]

    uniqueList = []
    uniqueListSec = isPerfect(dayOfWeekList, 3)
    maxIndex, maxValue, uniquePatternLength, uniquePatternLengthSec = 0, 0, 0, 0
    for i in range(len(maxValueList)):
        if len(maxValueList[i]) <= 2 or len(maxValueList[i]) == 0:
            continue
        if maxValueList[i][-1] > maxValue:
            if i > 4 and (len(uniqueListSec) == 0 or uniqueListSec[-1] == 0):
                continue
            else:
                maxValue = maxValueList[i][-1]
                maxIndex = i
                uniqueList.clear()
                uniqueList.extend(maxValueList[maxIndex])
    log.info("REAS :: RebuyPerfectPattern Logger :: maxIndexBef :: "+str(uniqueList)+" :: "+str(uniqueListSec)+" :: "+str(maxIndex))
    if len(uniqueList) != 0:
        uniqueList.pop(-1)
        uniquePatternLength = uniqueList[-1]
        uniqueList.pop(-1)
    else:
        return commonIntervalCase(userId, productId, intervalList, timestampList)
    if len(uniqueListSec) != 0:
        uniqueListSec.pop()
        uniquePatternLengthSec = uniqueListSec[-1]
        uniqueListSec.pop()
    log.info("REAS :: RebuyPerfectPattern Logger :: maxIndexAf :: "+str(uniqueList)+" :: "+str(uniqueListSec)+" :: "+str(maxIndex))
    if maxIndex == 0:
        return cyclicDayCase(userId, productId, timestampList, intervalList, dayList, uniqueList, uniquePatternLength,
                             holidays)
    elif maxIndex == 1:
        return cyclicNthWorkingDayCase(userId, productId, timestampList, intervalList, nWeekDayList, uniqueList,
                                       uniquePatternLength, holidays)
    elif maxIndex == 2:
        return cyclicRemNoOfDaysCase(userId, productId, timestampList, intervalList, remNoOfDaysList, uniqueList,
                                     uniquePatternLength, holidays)
    elif maxIndex == 3:
        return cyclicRemNoOfWeekDaysCase(userId, productId, timestampList, intervalList, remNoOfWeekDaysList,
                                         uniqueList, uniquePatternLength, holidays)

    elif maxIndex == 4:
        return cyclicRemNoOfWeekDaysCase(userId, productId, timestampList, intervalList, workingDays, uniqueList,
                                         uniquePatternLength, holidays)

    elif maxIndex == 5:
        return cyclicDayOfWeekCase(userId, productId, timestampList, intervalList, dayOfWeekList, weekOfMonthList, 1,
                                   uniqueList, uniqueListSec, uniquePatternLength, uniquePatternLengthSec, holidays)

    elif maxIndex == 6:
        return cyclicDayOfWeekCase(userId, productId, timestampList, intervalList, dayOfWeekList, lastWeekList, 2,
                                   uniqueList, uniqueListSec, uniquePatternLength, uniquePatternLengthSec, holidays)

    elif maxIndex == 7:
        return cyclicDayOfWeekCase(userId, productId, timestampList, intervalList, dayOfWeekList, lastWeekListSec, 3,
                                   uniqueList, uniqueListSec, uniquePatternLength, uniquePatternLengthSec, holidays)

    else:
        commonIntervalCase(userId, productId, intervalList, timestampList)


def perfectPurchase(dayList, dayOfWeekList, nWeekDayList, remNoOfDaysList, remNoOfWeekDaysList, weekOfMonthList,
                    cv_n_WorkingDay, cvRemainingNoOfDays, cvRemainingNoOfWeekDays, cvIntervals, cvDayOfWeek, cvMonth,
                    cvWeekOfMonth, productId, userId, cvPerMonthFreq, timestampList, intervalList, cvDay, holidays):
    log.info("REAS :: RebuyPerfectPattern Logger :: RE_BUY : <Perfect purchase>")
    personalizedReBuyTime = getCyclicPerfect(dayList, dayOfWeekList, nWeekDayList, remNoOfDaysList, remNoOfWeekDaysList,
                                             weekOfMonthList, productId, userId, timestampList, intervalList, holidays)
    if personalizedReBuyTime:
        return personalizedReBuyTime
    else:
        return commonIntervalCase(userId, productId, intervalList, timestampList)

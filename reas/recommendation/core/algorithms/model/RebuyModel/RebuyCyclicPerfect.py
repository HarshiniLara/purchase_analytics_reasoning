from datetime import date
from dateutil.relativedelta import relativedelta
import datetime

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.Rebuy import calculateSeqPerfect, getMonthlyDiff, getNextDate, processCyclicPerfect, last_day_of_month, \
    busyDayCount, get_n_weekDay, getMode, getNoOfWeekDaysRem, getNday, getLastNDay
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()
def cyclicDayCase(userId, productId, timestampList, intervalList, dayList, uniqueList, uniquePatternLength, holidays):
    dayList.clear()
    year_to_change = 0
    year_difference = []
    for i in range(len(timestampList)-1):
        year_difference.append(timestampList[i+1].year-timestampList[i].year)
    for i in year_difference:
        if i==0:
            year_to_change=1
    if year_to_change :
        pass
    else:
        year_variable = list(getMode(year_difference).keys())[0]
    for i in range(len(timestampList)):
        dayList.append(timestampList[i].day)
    log.info("REAS :: RebuyCyclicPerfect Logger :: RE_BUY :: < RebuyCyclicPerfect :: cyclicDayCase > ")
    day = calculateSeqPerfect(uniqueList)
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    nextDate = last_date
    isPerfect = False
    if getMonthlyDiff(timestampList) != 0:
        monthDiff = getMonthlyDiff(timestampList)
    else:
        monthDiff = 1
    if len(set(uniqueList)) == 1:
        nextDate = getNextDate(timestampList, nextDate)
        isPerfect = True
    else:
        nextDate = processCyclicPerfect(dayList, day, timestampList, last_date)
    if last_day_of_month(nextDate) < day:
        nextDate = date(nextDate.year, nextDate.month, nextDate.day)
    else:
        nextDate = date(nextDate.year, nextDate.month, nextDate.day)
        if nextDate == last_date or nextDate < last_date:
            nextDate = nextDate + relativedelta(months=monthDiff)
    if monthDiff == 1:
        monthKey = Constants.REBUY_MONTH_KEY_FORMAT
    else:
        monthKey = Constants.REBUY_MONTHS_KEY_FORMAT
    if year_to_change==0:
        nextDate = nextDate + relativedelta(year= nextDate.year+ year_variable)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    if not isPerfect:
        return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "21",
                str(uniqueList[:uniquePatternLength]) + Constants.REBUY_ORDINAL_KEY]
    else:
        return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "11",
                str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey + "$" + str(
                    nextDate.day) + Constants.REBUY_ORDINAL_KEY]


def cyclicNthWorkingDayCase(userId, productId, timestampList, intervalList, nWeekDayList, uniqueList,
                            uniquePatternLength, holidays):
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    nWeekDayList.clear()
    for i in range(len(timestampList)):
        nWeekDayList.append(busyDayCount(date(timestampList[i].year, timestampList[i].month, 1),
                                         date((timestampList[i] + datetime.timedelta(days=1)).year,
                                              (timestampList[i] + datetime.timedelta(days=1)).month,
                                              (timestampList[i] + datetime.timedelta(days=1)).day), holidays))
    log.info("REAS :: RebuyCyclicPerfect Logger :: RE_BUY :: < RebuyCyclicPerfect :: cyclicNthWorkingDayCase > ")
    nthWeekDay = calculateSeqPerfect(uniqueList)
    nextDate = last_date
    isPerfect = False
    if getMonthlyDiff(timestampList) != 0:
        monthDiff = getMonthlyDiff(timestampList)
    else:
        monthDiff = 1
    if len(set(uniqueList)) == 1:
        nextDate = getNextDate(timestampList, nextDate)
        isPerfect = True
    else:
        nextDate = processCyclicPerfect(nWeekDayList, nthWeekDay, timestampList, last_date)
    firstDate = date(nextDate.year, nextDate.month, 1)
    nextDate = date(nextDate.year, nextDate.month, get_n_weekDay(nthWeekDay, firstDate, holidays))
    if nextDate == last_date or nextDate < last_date:
        nextDate += relativedelta(months=monthDiff)
        firstDate = date(nextDate.year, nextDate.month, 1)
        nextDate = date(nextDate.year, nextDate.month, get_n_weekDay(nthWeekDay, firstDate, holidays))
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    if monthDiff == 1:
        monthKey = Constants.REBUY_MONTH_KEY_FORMAT
    else:
        monthKey = Constants.REBUY_MONTHS_KEY_FORMAT
    if not isPerfect:
        return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "24",
                str(uniqueList[:uniquePatternLength]) + Constants.REBUY_ORDINAL_KEY]
    else:
        return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "18",
                str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey + "$" + str(
                    nthWeekDay) + Constants.REBUY_ORDINAL_KEY]


def cyclicRemNoOfDaysCase(userId, productId, timestampList, intervalList, remNoOfDaysList, uniqueList,
                          uniquePatternLength, holidays):
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    remNoOfDaysList.clear()
    for i in range(len(timestampList)):
        remNoOfDaysList.append(
            last_day_of_month(date(timestampList[i].year, timestampList[i].month, timestampList[i].day)) -
            timestampList[i].day + 1)
    log.info("REAS :: RebuyCyclicPerfect Logger :: RE_BUY :: < RebuyCyclicPerfect :: cyclicRemNoOfDaysCase > ")
    remNoOfDays = calculateSeqPerfect(uniqueList)
    nextDate = last_date
    isPerfect = False
    if getMonthlyDiff(timestampList) != 0:
        monthDiff = getMonthlyDiff(timestampList)
    else:
        monthDiff = 1
    if len(set(uniqueList)) == 1:
        nextDate = getNextDate(timestampList, nextDate)
        isPerfect = True
    else:
        nextDate = processCyclicPerfect(remNoOfDaysList, remNoOfDays, timestampList, last_date)
    if last_day_of_month(nextDate) - remNoOfDays <= 0:
        nextDate = date(nextDate.year, nextDate.month, 1)
        if nextDate == last_date or nextDate < last_date:
            nextDate += relativedelta(months=monthDiff)
            if last_day_of_month(nextDate) - remNoOfDays <= 0:
                nextDate = date(nextDate.year, nextDate.month, 1)
            else:
                nextDate = date(nextDate.year, nextDate.month, last_day_of_month(nextDate) - remNoOfDays + 1)
    else:
        nextDate = date(nextDate.year, nextDate.month, last_day_of_month(nextDate) - remNoOfDays + 1)
        if nextDate == last_date or nextDate < last_date:
            nextDate += relativedelta(months=monthDiff)
            if last_day_of_month(nextDate) - remNoOfDays <= 0:
                nextDate = date(nextDate.year, nextDate.month, 1)
            else:
                nextDate = date(nextDate.year, nextDate.month, last_day_of_month(nextDate) - remNoOfDays + 1)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    if monthDiff == 1:
        monthKey = Constants.REBUY_MONTH_KEY_FORMAT
    else:
        monthKey = Constants.REBUY_MONTHS_KEY_FORMAT
    if not isPerfect:
        return [userId, productId, rebuyTime, len(timestampList), howLong, "", ""]
    else:
        if remNoOfDays == 1:
            return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "14",
                    str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey]
        else:
            return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "15",
                    str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey + "$" + str(
                        remNoOfDays) + Constants.REBUY_NUMBER_KEY]


def cyclicRemNoOfWeekDaysCase(userId, productId, timestampList, intervalList, remNoOfWeekDaysList, uniqueList,
                              uniquePatternLength, holidays):
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    flag = False
    workingDays = []
    for i in range(len(timestampList)):
        workingDays.append(busyDayCount(date(timestampList[i].year, timestampList[i].month, timestampList[i].day),
                                        date(timestampList[i].year, timestampList[i].month, last_day_of_month(
                                            date(timestampList[i].year, timestampList[i].month,
                                                 timestampList[i].day))), holidays))
    if 50 not in remNoOfWeekDaysList:
        remNoOfWeekDaysList.clear()
        for i in range(len(timestampList)):
            remNoOfWeekDaysList.append(
                busyDayCount(date(timestampList[i].year, timestampList[i].month, timestampList[i].day),
                             date(timestampList[i].year, timestampList[i].month, last_day_of_month(
                                 date(timestampList[i].year, timestampList[i].month, timestampList[i].day))),
                             holidays))
        flag = True
    log.info("REAS :: RebuyCyclicPerfect Logger :: RE_BUY :: < RebuyCyclicPerfect :: cyclicRemNoOfWeekDaysCase > ")
    remNoOfWeekDays = calculateSeqPerfect(uniqueList)
    nextDate = last_date
    isPerfect = False
    if getMonthlyDiff(timestampList) != 0:
        monthDiff = getMonthlyDiff(timestampList)
    else:
        monthDiff = 1
    if len(set(uniqueList)) == 1:
        nextDate = getNextDate(timestampList, nextDate)
        isPerfect = True
    else:
        nextDate = processCyclicPerfect(remNoOfWeekDaysList, remNoOfWeekDays, timestampList, last_date)
    if remNoOfWeekDays == 50:
        workingDayMode = list(getMode(workingDays).keys())[0]
        nextDate = date(nextDate.year, nextDate.month, getNoOfWeekDaysRem(workingDayMode, nextDate, holidays))
        if nextDate == last_date or nextDate < last_date:
            nextDate = nextDate + relativedelta(months=monthDiff)
            nextDate = date(nextDate.year, nextDate.month, getNoOfWeekDaysRem(workingDayMode, nextDate, holidays))
    elif not flag:
        firstDate = date(nextDate.year, nextDate.month, 1)
        nextDate = date(nextDate.year, nextDate.month, get_n_weekDay(remNoOfWeekDays, firstDate, holidays))
        if nextDate == last_date or nextDate < last_date:
            nextDate = nextDate + relativedelta(months=monthDiff)
            firstDate = date(nextDate.year, nextDate.month, 1)
            nextDate = date(nextDate.year, nextDate.month, get_n_weekDay(remNoOfWeekDays, firstDate, holidays))
    else:
        nextDate = date(nextDate.year, nextDate.month, getNoOfWeekDaysRem(remNoOfWeekDays, nextDate, holidays))
        if nextDate == last_date or nextDate < last_date:
            nextDate = nextDate + relativedelta(months=monthDiff)
            nextDate = date(nextDate.year, nextDate.month, getNoOfWeekDaysRem(remNoOfWeekDays, nextDate, holidays))
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    if monthDiff == 1:
        monthKey = Constants.REBUY_MONTH_KEY_FORMAT
    else:
        monthKey = Constants.REBUY_MONTHS_KEY_FORMAT
    if not isPerfect:
        if flag:
            return [userId, productId, rebuyTime, len(timestampList), howLong, "", ""]
        else:
            return [userId, productId, rebuyTime, len(timestampList), howLong, "", ""]
    else:
        if remNoOfWeekDays == 1:
            return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "16",
                    str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey]
        else:
            return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "17",
                    str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey + "$" + str(
                        remNoOfWeekDays) + Constants.REBUY_NUMBER_KEY]


def cyclicDayOfWeekCase(userId, productId, timestampList, intervalList, dayOfWeekList, weekOfMonthList, flag,
                        uniqueList, uniqueList1, uniquePatternLength, uniquePatternLengthSec, holidays):
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    nextDate = last_date
    isPerfect = False
    log.info("REAS :: RebuyCyclicPerfect Logger :: RE_BUY :: < RebuyCyclicPerfect :: cyclicDayOfWeekCase > ")
    day = calculateSeqPerfect(uniqueList1)
    week = calculateSeqPerfect(uniqueList)
    if getMonthlyDiff(timestampList) != 0:
        monthDiff = getMonthlyDiff(timestampList)
    else:
        monthDiff = 1
    if len(set(uniqueList1)) == 1 and len(set(uniqueList)) == 1:
        if last_date.day % 7 != 0 or last_date.day < 7:
            dateWeek = last_date.day // 7 + 1
        else:
            dateWeek = last_date.day // 7
        if flag == 2 or flag == 3:
            if dateWeek == 4 or dateWeek == 5:
                dateWeek == 10
        nextDate = getNextDate(timestampList, nextDate)
        isPerfect = True
    else:
        nextDate = processCyclicPerfect(dayOfWeekList, day, timestampList, nextDate)
    if flag == 1:
        nextDate = getNday(nextDate, week, day)
        if nextDate == last_date or nextDate < last_date:
            nextDate += relativedelta(months=monthDiff)
            nextDate = getNday(nextDate, week, day)
    elif flag == 2:
        if week == 10:
            nextDate = getLastNDay(nextDate, day)
            if nextDate == last_date or nextDate < last_date:
                nextDate += relativedelta(months=monthDiff)
                nextDate = getLastNDay(nextDate, day)
        else:
            nextDate = getLastNDay(nextDate, day)
            if nextDate.day % 7 != 0 or nextDate.day < 7:
                week = nextDate.day // 7 + 1
            else:
                week = nextDate.day // 7 - week
            nextDate = getNday(nextDate, week, day)
            if nextDate == last_date or nextDate < last_date:
                nextDate += relativedelta(months=monthDiff)
                nextDate = getLastNDay(nextDate, day)
                if nextDate.day % 7 != 0 or nextDate.day < 7:
                    week = nextDate.day // 7 + 1
                else:
                    week = nextDate.day // 7 - week
                nextDate = getNday(nextDate, week, day)
    elif flag == 3:
        if week == 10:
            nextDate = getLastNDay(nextDate, day)
            if nextDate == last_date or nextDate < last_date:
                nextDate += relativedelta(months=monthDiff)
                nextDate = getLastNDay(nextDate, day)
        else:
            nextDate = getNday(nextDate, week, day)
            if nextDate == last_date or nextDate < last_date:
                nextDate += relativedelta(months=monthDiff)
                nextDate = getNday(nextDate, week, day)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    if monthDiff == 1:
        monthKey = Constants.REBUY_MONTH_KEY_FORMAT
    else:
        monthKey = Constants.REBUY_MONTHS_KEY_FORMAT
    if uniquePatternLength < uniquePatternLengthSec:
        uniquePatternLengthSec = uniquePatternLength
    else:
        uniquePatternLength = uniquePatternLengthSec
    if len(set(uniqueList)) == 1 and len(set(uniqueList1)) == 1:
        flag = 1
    if not isPerfect:
        return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "22",
                str(uniqueList[:uniquePatternLengthSec]) + Constants.REBUY_DAY_KEY + "$" + str(
                    uniqueList[:uniquePatternLength]) + Constants.REBUY_ORDINAL_KEY]
    else:
        if flag == 1:
            return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "12",
                    str(week) + Constants.REBUY_ORDINAL_KEY + "$" + str(day) + Constants.REBUY_DAY_KEY]
        else:
            if week == 10:
                return [userId, productId, rebuyTime, len(timestampList), howLong,
                        Constants.REBUY_STATIC_KEY_FORMAT + "13",
                        str(monthDiff) + Constants.REBUY_NUMBER_KEY + "$" + monthKey + "$" + str(
                            day) + Constants.REBUY_DAY_KEY]
            else:
                return [userId, productId, rebuyTime, len(timestampList), howLong,
                        Constants.REBUY_STATIC_KEY_FORMAT + "22",
                        str(uniqueList[:uniquePatternLengthSec]) + Constants.REBUY_DAY_KEY + "$" + str(
                            uniqueList[:uniquePatternLength]) + Constants.REBUY_ORDINAL_KEY]

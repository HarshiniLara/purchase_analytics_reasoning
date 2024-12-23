import datetime
from datetime import date
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyPerfectPattern import getCyclicPerfect
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()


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


def randomPurchase(userId, productId, timestampList, intervalList, dayList, dayOfWeekList, nWeekDayList,
                   remNoOfDaysList, remNoOfWeekDaysList, weekOfMonthList, holidays):
    log.info("REAS :: RebuyRandomPattern Logger :: RE_BUY : <Random purchase>")
    personalizedReBuyTime = getCyclicPerfect(dayList, dayOfWeekList, nWeekDayList, remNoOfDaysList, remNoOfWeekDaysList,
                                             weekOfMonthList, productId, userId, timestampList, intervalList, holidays)
    if personalizedReBuyTime:
        return personalizedReBuyTime
    if getMode(intervalList) is None:
        modeInterval = 0
    else:
        modeInterval = list(getMode(intervalList).keys())[0]
    nextDate = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day) + datetime.timedelta(
        days=modeInterval)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    return [userId, productId, rebuyTime, len(timestampList), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "9",
            str(modeInterval) + Constants.REBUY_NUMBER_KEY]

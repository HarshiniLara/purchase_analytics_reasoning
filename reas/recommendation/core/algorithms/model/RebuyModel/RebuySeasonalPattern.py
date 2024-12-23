import datetime
from datetime import date

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.Rebuy import getIntervalList, getMode, getMaxKey
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()

def predict(intervalList, switchMap, repetitionMap):
    if len(intervalList) == 1:
        return intervalList[0]
    currState = intervalList[-1]
    prevState = intervalList[-2]
    stateList = []
    count = 1
    for i in range(len(intervalList) - 1, 0, -1):
        prevState = intervalList[i - 1]
        if prevState != currState:
            break
        else:
            count += 1
    stateList.append(prevState)
    stateList.append(currState)
    if str(stateList) in list(repetitionMap.keys()):
        if count < repetitionMap[str(stateList)][0]:
            return currState
        else:
            return getMaxKey(switchMap[str(stateList)])
    else:
        key, value, max_value, flag = 0, 0, 0, 0
        for key_dict, value_dict in switchMap.items():
            if ", "+str(currState):
                flag = 1
                value = getMaxKey(value_dict)
                if value > max_value:
                    key = getMaxKey(value_dict)
                    max_value = value
        if flag == 0:
            intervalList.pop()
            key = predict(intervalList, switchMap, repetitionMap)
        return key


def seasonalPurchase(userId, productId, intervalList, timestampList, holidays):
    log.info("REAS :: RebuySeasonalPattern Logger :: RE_BUY : <Seasonal purchase>")
    log.info("REAS :: RebuySeasonalPattern Logger :: RE_BUY : <Getting interval list>")
    intervalList = getIntervalList(timestampList)
    last_date = date(timestampList[-1].year, timestampList[-1].month, timestampList[-1].day)
    firstDate = date(timestampList[0].year, timestampList[0].month, timestampList[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    uniqueSet = list(set(intervalList))
    if len(uniqueSet) == 1:
        nextDate = last_date + datetime.timedelta(days=uniqueSet[0])
        rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
        return [userId, productId, rebuyTime, len(timestampList), howLong, "", ""]
    switchMap = {}
    repetitionMap = {}
    prevState, count, currState, nextState = 0, 0, intervalList[0], intervalList[1]
    switchList = [prevState, currState]
    for i in range(1, len(intervalList) - 1):
        nextState = intervalList[i]
        if currState == nextState:
            count += 1
        else:
            if str(switchList) in list(switchMap.keys()):
                if nextState in list(switchMap[str(switchList)].keys()):
                    switchMap[str(switchList)][nextState] = switchMap[str(switchList)][nextState] + 1
                    switchMap[str(switchList)] = switchMap[str(switchList)]
                else:
                    switchMap[str(switchList)][nextState] = 1
            else:
                nextStateMap = {nextState: 1}
                switchMap[str(switchList)] = nextStateMap
            if str(switchList) in list(repetitionMap.keys()):
                countList = repetitionMap[str(switchList)]
                countList.append(count)
                repetitionMap[str(switchList)] = countList
            else:
                countList = [count]
                repetitionMap[str(switchList)] = countList
            prevState = currState
            switchList[0] = prevState
            count = 1
        currState = nextState
        switchList[1] = currState
    for key, value in repetitionMap.items():
        if getMode(value) is None:
            val = 0
        else:
            val = list(getMode(value).keys())[0]
        repetitionMap[key] = [val]
    log.info("REAS :: RebuySeasonalPattern Logger :: RE_BUY : <Prediction call to get next interval>")
    nextInterval = predict(intervalList, switchMap, repetitionMap)
    nextDate = last_date + datetime.timedelta(days=nextInterval)
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    return [userId, productId, rebuyTime, len(timestampList), howLong, "", ""]


import pandas
import datetime
from datetime import date
from datetime import timedelta

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Rebuy, Constants


def getGlobalRebuyTime(productId, listOfTimestampList):
    diffFreq = {}
    maxDiffFreq = {}

    for i in range(len(listOfTimestampList)):
        for j in range(len(listOfTimestampList[i])):
            diff = abs(listOfTimestampList[i][j] - listOfTimestampList[i][j]).days
            if diff in diffFreq.keys():
                diffFreq[diff] += 1
            else:
                diffFreq[diff] = 1
        maxDiff1 = Rebuy.getMaxKey(diffFreq)
        if maxDiff1 in maxDiffFreq.keys():
            maxDiffFreq[maxDiff1] += 1
        else:
            maxDiffFreq[maxDiff1] = 1
    maxDiff2 = Rebuy.getMaxKey(maxDiffFreq)
    return maxDiff2


def getSingleTransRebuyTime(productId, nextBuyInterval, userId, timestamplist):
    lastDate = timestamplist[-1]
    nextDate = date(lastDate.year, lastDate.month, lastDate.day) + timedelta(days=int(nextBuyInterval))
    rebuyTime = int(datetime.datetime(nextDate.year, nextDate.month, nextDate.day, 0, 0, 0).timestamp())
    firstDate = date(timestamplist[0].year, timestamplist[0].month, timestamplist[0].day)
    howLong = int(datetime.datetime(firstDate.year, firstDate.month, firstDate.day, 0, 0, 0).timestamp())
    return list[userId, productId, rebuyTime, len(
        timestamplist), howLong, Constants.REBUY_STATIC_KEY_FORMAT + "9", nextBuyInterval + Constants.REBUY_NUMBER_KEY]


def getSingleTransRebuyTimeDF(inputDF):
    inputDF_dict = inputDF.to_dict("records")
    finalDF = []
    for row in inputDF_dict:
        finalDF.append(
            getSingleTransRebuyTime(row[Constants.PRODUCT_ID_COLUMN], row[Constants.REBUY_NEXT_BUY_TIME_COLUMN],
                                    row[Constants.USER_ID_COLUMN], row[Constants.REBUY_TIMESTAMP_COLUMN]))
    df = pandas.DataFrame(finalDF,
                          columns=["user", "product", "nextBuyTime", "count",
                                   "howLong", "staticKey", "dynamicKey"])
    return df

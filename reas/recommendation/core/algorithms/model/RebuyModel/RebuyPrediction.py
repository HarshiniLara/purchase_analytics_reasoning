import sys

import numpy as np
import pandas
import pickle
import sklearn.ensemble

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel import Constants
# from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.Rebuy
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyFeatureGeneration import convertArray
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyPerfectPattern import perfectPurchase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuyRandomPattern import randomPurchase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuySeasonalPattern import seasonalPurchase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.RebuySequentialPattern import sequentialPurchase
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.model.RebuyModel.logger_rebuy import RebuyLogger

log = RebuyLogger()


def getPrediction(inputDF,model):
    x = ['reas_user_id',
         'reas_product_id',
         'timestamplist',
         'count',
         'mean_intervals',
         'mean_day',
         'dayList',
         'mean_month',
         'mean_dayOfWeek',
         'dayOfWeekList',
         'mean_weekOfMonth',
         'weekOfMonthList',
         'mean_noOfDaysRemaining',
         'noOfDaysRemainingList',
         'mean_noOfDaysInMonth',
         'sd_remainingNoOfWeekDays',
         'mean_remainingNoOfWeekDays',
         'remainingNoOfWeekDaysList',
         'sd_n_weekday',
         'mean_n_weekday',
         'n_weekdayList',
         'sd_remainingNoOfWeeks',
         'mean_remainingNoOfWeeks',
         'sd_monthDiff',
         'mean_monthDiff',
         'intervalList',
         'cv_remainingNoOfWeeks']
    featureDF = inputDF.drop(x, axis=1)
    featureDF = np.nan_to_num(featureDF, nan=0, posinf=0, neginf=0)
    # loaded_model = pickle.load(open("RebuyGlobalModelPythonVersion_3.6.pkl", 'rb'))
    predictions = model.predict(featureDF)
    inputDF[Constants.REBUY_PREDICTED_LABEL_COLUMN] = predictions
    return inputDF


def getRebuyTime(predictionDF, holidays):
    log.info("REAS :: RebuyPrediction Logger :: RE_BUY : <Map call to perfect purchase case>")
    predictionDF_perfectPattern = predictionDF[predictionDF[Constants.REBUY_PREDICTED_LABEL_COLUMN] == 2]
    featureDF = predictionDF_perfectPattern
    featureDF[Constants.REBUY_HOLIDAYS] = convertArray(holidays, featureDF.shape[0])
    predictionDF_perfectPattern = featureDF.to_dict("records")
    rebuyDf = []
    for row in predictionDF_perfectPattern:
        rebuyDf.append(
            perfectPurchase(row[Constants.REBUY_DAY_LIST_COLUMN], row[Constants.REBUY_DAY_OF_WEEK_LIST_COLUMN],
                            row[Constants.REBUY_N_WEEKDAY_LIST_COLUMN],
                            row[Constants.REBUY_NO_OF_DAYS_REMAINING_LIST_COLUMN],
                            row[Constants.REBUY_NO_OF_WEEK_DAYS_REMAINING_LIST_COLUMN],
                            row[Constants.REBUY_WEEK_OF_MONTH_LIST_COLUMN],
                            row[Constants.REBUY_CV_N_WEEKDAY_COLUMN],
                            row[Constants.REBUY_CV_NO_OF_DAYS_REMAINING_COLUMN],
                            row[Constants.REBUY_CV_NO_OF_WEEK_DAYS_REMAINING_COLUMN],
                            row[Constants.REBUY_CV_INTERVALS_COLUMN],
                            row[Constants.REBUY_CV_DAY_OF_WEEK_COLUMN],
                            row[Constants.REBUY_CV_MONTH_COLUMN],
                            row[Constants.REBUY_CV_WEEK_OF_MONTH_COLUMN],
                            row[Constants.PRODUCT_ID_COLUMN],
                            row[Constants.USER_ID_COLUMN],
                            row[Constants.REBUY_MEAN_CV_PER_MONTH_FREQUENCY_COLUMN],
                            row[Constants.REBUY_TIMESTAMP_COLUMN],
                            row[Constants.REBUY_INTERVAL_LIST_COLUMN],
                            row[Constants.REBUY_CV_DAY_COLUMN],
                            row[Constants.REBUY_HOLIDAYS],
                            ))
    rebuyOutputDF_perfectPattern = pandas.DataFrame(rebuyDf,
                                                    columns=["user", "product", "nextBuyTime", "count",
                                                             "howLong", "staticKey", "dynamicKey"])
    log.info("REAS :: RebuyPrediction Logger :: RE_BUY : <Map call to seasonal purchase case>")
    predictionDF_seasonalPattern = predictionDF[predictionDF[Constants.REBUY_PREDICTED_LABEL_COLUMN] == 5]
    featureDF = predictionDF_seasonalPattern
    featureDF[Constants.REBUY_HOLIDAYS] = convertArray(holidays, featureDF.shape[0])
    predictionDF_seasonalPattern = featureDF.to_dict("records")
    rebuyDf = []
    for row in predictionDF_seasonalPattern:
        rebuyDf.append(
            seasonalPurchase(
                row[Constants.USER_ID_COLUMN],
                row[Constants.PRODUCT_ID_COLUMN],
                row[Constants.REBUY_INTERVAL_LIST_COLUMN],
                row[Constants.REBUY_TIMESTAMP_COLUMN],
                row[Constants.REBUY_HOLIDAYS],
            ))
    rebuyOutputDF_seasonalPattern = pandas.DataFrame(rebuyDf,
                                                     columns=["user", "product", "nextBuyTime", "count",
                                                              "howLong", "staticKey", "dynamicKey"])
    log.info("REAS :: RebuyPrediction Logger :: RE_BUY : <Map call to sequential purchase case>")
    predictionDF_sequentialPattern = predictionDF[predictionDF[Constants.REBUY_PREDICTED_LABEL_COLUMN] == 6]
    featureDF = predictionDF_sequentialPattern
    featureDF[Constants.REBUY_HOLIDAYS] = convertArray(holidays, featureDF.shape[0])
    predictionDF_sequentialPattern = featureDF.to_dict("records")
    rebuyDf = []
    for row in predictionDF_sequentialPattern:
        rebuyDf.append(
            sequentialPurchase(
                row[Constants.USER_ID_COLUMN],
                row[Constants.PRODUCT_ID_COLUMN],
                row[Constants.REBUY_INTERVAL_LIST_COLUMN],
                row[Constants.REBUY_TIMESTAMP_COLUMN],
                row[Constants.REBUY_DAY_LIST_COLUMN],
                row[Constants.REBUY_DAY_OF_WEEK_LIST_COLUMN],
                row[Constants.REBUY_N_WEEKDAY_LIST_COLUMN],
                row[Constants.REBUY_NO_OF_DAYS_REMAINING_LIST_COLUMN],
                row[Constants.REBUY_NO_OF_WEEK_DAYS_REMAINING_LIST_COLUMN],
                row[Constants.REBUY_WEEK_OF_MONTH_LIST_COLUMN],
                row[Constants.REBUY_HOLIDAYS],
            ))
    rebuyOutputDF_sequentialPattern = pandas.DataFrame(rebuyDf,
                                                       columns=["user", "product", "nextBuyTime", "count",
                                                                "howLong", "staticKey", "dynamicKey"])
    log.info("REAS :: RebuyPrediction Logger :: RE_BUY : <Map call to random purchase case>")
    predictionDF_randomPattern = predictionDF[predictionDF[Constants.REBUY_PREDICTED_LABEL_COLUMN] == 1]
    featureDF = predictionDF_randomPattern
    featureDF[Constants.REBUY_HOLIDAYS] = convertArray(holidays, featureDF.shape[0])
    predictionDF_randomPattern = featureDF.to_dict("records")
    rebuyDf = []
    for row in predictionDF_randomPattern:
        rebuyDf.append(
            randomPurchase(
                row[Constants.USER_ID_COLUMN],
                row[Constants.PRODUCT_ID_COLUMN],
                row[Constants.REBUY_TIMESTAMP_COLUMN],
                row[Constants.REBUY_INTERVAL_LIST_COLUMN],
                row[Constants.REBUY_DAY_LIST_COLUMN],
                row[Constants.REBUY_DAY_OF_WEEK_LIST_COLUMN],
                row[Constants.REBUY_N_WEEKDAY_LIST_COLUMN],
                row[Constants.REBUY_NO_OF_DAYS_REMAINING_LIST_COLUMN],
                row[Constants.REBUY_NO_OF_WEEK_DAYS_REMAINING_LIST_COLUMN],
                row[Constants.REBUY_WEEK_OF_MONTH_LIST_COLUMN],
                row[Constants.REBUY_HOLIDAYS]
            ))
    rebuyOutputDF_randomPurchase = pandas.DataFrame(rebuyDf,
                                                    columns=["user", "product", "nextBuyTime", "count",
                                                             "howLong", "staticKey", "dynamicKey"])
    reBuyOutputDF = pandas.concat(
        [rebuyOutputDF_perfectPattern, rebuyOutputDF_seasonalPattern, rebuyOutputDF_sequentialPattern,
         rebuyOutputDF_randomPurchase])
    return reBuyOutputDF

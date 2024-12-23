import pandas as pd
import Constants
import Rebuy

import logging
import pickle
from sklearn.ensemble import RandomForestClassifier
import numpy as np

""" Training File for Rebuy Model """

# def convertArray(string, length):
#     column = []
#     array = string.split(",")
#     for i in range(len(array)):
#         array[i] = int(array[i])
#     for i in range(length):
#         column.append(array)
#     return column
#
#
# def getFeatures(
#         inputDF: pd.DataFrame,
#         holidays: str):
#     inputDF = inputDF
#     inputDF = inputDF
#     inputDF[Constants.TIMESTAMP_COLUMN] = pd.to_datetime(inputDF[Constants.TIMESTAMP_COLUMN], unit="s",
#                                                          errors='coerce')
#     inputDF = inputDF.sort_values(
#         by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN,
#             Constants.TIMESTAMP_COLUMN])
#     inputDF[Constants.REBUY_NEXT_PURCHASE_COLUMN] = \
#         inputDF.groupby(by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN])[
#             Constants.TIMESTAMP_COLUMN].shift(
#             -1)
#     inputDF[Constants.REBUY_NEXT_PURCHASE_COLUMN].fillna(inputDF[Constants.TIMESTAMP_COLUMN], inplace=True)
#     inputDF.loc[:, Constants.REBUY_HOLIDAYS] = convertArray(holidays, inputDF.shape[0])
#     inputDF = Rebuy.getWorkingDays(inputDF)
#     inputDF[Constants.REBUY_DAY_COLUMN] = inputDF[Constants.TIMESTAMP_COLUMN].dt.day
#     inputDF[Constants.REBUY_MONTH_COLUMN] = inputDF[Constants.TIMESTAMP_COLUMN].dt.month
#     inputDF[Constants.REBUY_YEAR_COLUMN] = inputDF[Constants.TIMESTAMP_COLUMN].dt.year
#     inputDF[Constants.REBUY_DAY_OF_WEEK_COLUMN] = inputDF[Constants.TIMESTAMP_COLUMN].dt.weekday + 1
#     inputDF.loc[inputDF[Constants.REBUY_DAY_OF_WEEK_COLUMN] == 8, Constants.REBUY_DAY_OF_WEEK_COLUMN] = 1
#     inputDF[Constants.REBUY_WEEK_OF_MONTH_COLUMN] = inputDF.apply(
#         lambda row: Rebuy.week_of_month(row[Constants.TIMESTAMP_COLUMN]), axis=1)
#     inputDF[Constants.REBUY_LAST_DAY_OF_MONTH_COLUMN] = (
#             inputDF[Constants.TIMESTAMP_COLUMN] + pd.offsets.MonthEnd(n=0)).dt.date
#     inputDF[Constants.REBUY_LAST_DAY_OF_MONTH_COLUMN] = pd.to_datetime(
#         inputDF[Constants.REBUY_LAST_DAY_OF_MONTH_COLUMN], errors='coerce')
#     inputDF[Constants.REBUY_NO_OF_DAYS_REMAINING_COLUMN] = (inputDF[Constants.REBUY_LAST_DAY_OF_MONTH_COLUMN] -
#                                                             inputDF[Constants.TIMESTAMP_COLUMN]).dt.days + 1
#     inputDF[Constants.REBUY_NO_OF_DAYS_IN_MONTH_COLUMN] = inputDF[Constants.REBUY_LAST_DAY_OF_MONTH_COLUMN].dt.day
#     countDS = inputDF.groupby([Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN, Constants.REBUY_YEAR_COLUMN,
#                                Constants.REBUY_MONTH_COLUMN])[Constants.MONTHS_DIFFERENCE].count().reset_index(
#         name=Constants.COUNT)
#     yearlyCountDS = countDS.groupby(
#         [Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN, Constants.REBUY_YEAR_COLUMN]).agg(
#         {Constants.COUNT: [Constants.STANDARD_DEVIATION, Constants.MEAN]}).reset_index()
#     yearlyCountDS.columns = yearlyCountDS.columns.get_level_values(1) + yearlyCountDS.columns.get_level_values(0)
#     yearlyCountDS.rename(columns={Constants.STD_COUNT: Constants.REBUY_SD_PER_YEAR_FREQUENCY_COLUMN,
#                                   Constants.MEAN_COUNT: Constants.REBUY_MEAN_PER_YEAR_FREQUENCY_COLUMN},
#                          inplace=True)
#     yearlyCountDS[Constants.REBUY_CV_PER_YEAR_FREQUENCY_COLUMN] = yearlyCountDS[
#                                                                       Constants.REBUY_SD_PER_YEAR_FREQUENCY_COLUMN] / \
#                                                                   yearlyCountDS[
#                                                                       Constants.REBUY_MEAN_PER_YEAR_FREQUENCY_COLUMN]
#     yearlyCountDS = yearlyCountDS.groupby(
#         [Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN]).agg(
#         {Constants.REBUY_SD_PER_YEAR_FREQUENCY_COLUMN: Constants.MEAN,
#          Constants.REBUY_CV_PER_YEAR_FREQUENCY_COLUMN: Constants.MEAN}).reset_index()
#     # yearlyCountDS.columns = yearlyCountDS.columns.get_level_values(1) + yearlyCountDS.columns.get_level_values(0)
#     yearlyCountDS.rename(
#         columns={Constants.REBUY_SD_PER_YEAR_FREQUENCY_COLUMN: Constants.REBUY_MEAN_SD_PER_YEAR_FREQUENCY_COLUMN,
#                  Constants.REBUY_CV_PER_YEAR_FREQUENCY_COLUMN: Constants.REBUY_MEAN_CV_PER_YEAR_FREQUENCY_COLUMN},
#         inplace=True)
#     countDS = countDS.groupby(
#         [Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN, Constants.REBUY_MONTH_COLUMN]).agg(
#         {Constants.COUNT: [Constants.STANDARD_DEVIATION, Constants.MEAN, Constants.COUNT]}).reset_index()
#     countDS.columns = countDS.columns.get_level_values(1) + countDS.columns.get_level_values(0)
#     countDS.rename(columns={Constants.STD_COUNT: Constants.REBUY_SD_PER_MONTH_FREQUENCY_COLUMN,
#                             Constants.MEAN_COUNT: Constants.REBUY_MEAN_PER_MONTH_FREQUENCY_COLUMN,
#                             Constants.COUNT_COUNT: Constants.REBUY_YEARLY_MONTH_FREQUENCY_COLUMN},
#                    inplace=True)
#     countDS[Constants.REBUY_CV_PER_MONTH_FREQUENCY_COLUMN] = countDS[
#                                                                  Constants.REBUY_SD_PER_MONTH_FREQUENCY_COLUMN] / \
#                                                              countDS[
#                                                                  Constants.REBUY_MEAN_PER_MONTH_FREQUENCY_COLUMN]
#     countDS.drop([Constants.REBUY_MEAN_PER_MONTH_FREQUENCY_COLUMN], axis=1, inplace=True)
#     countDS = countDS.groupby(
#         [Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN]).agg(
#         {Constants.REBUY_YEARLY_MONTH_FREQUENCY_COLUMN: Constants.MEAN,
#          Constants.REBUY_SD_PER_MONTH_FREQUENCY_COLUMN: Constants.MEAN,
#          Constants.REBUY_CV_PER_MONTH_FREQUENCY_COLUMN: Constants.MEAN}).reset_index()
#     countDS.rename(
#         columns={Constants.REBUY_YEARLY_MONTH_FREQUENCY_COLUMN: Constants.REBUY_MEAN_YEARLY_MONTH_FREQUENCY_COLUMN,
#                  Constants.REBUY_SD_PER_MONTH_FREQUENCY_COLUMN: Constants.REBUY_MEAN_SD_PER_MONTH_FREQUENCY_COLUMN,
#                  Constants.REBUY_CV_PER_MONTH_FREQUENCY_COLUMN: Constants.REBUY_MEAN_CV_PER_MONTH_FREQUENCY_COLUMN},
#         inplace=True)
#     countDS = pd.merge(countDS, yearlyCountDS, how='left',
#                        on=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN])
#     countDS.rename(columns={Constants.USER_ID_COLUMN: Constants.REBUY_USER_ID_COLUMN,
#                             Constants.PRODUCT_ID_COLUMN: Constants.REBUY_PRODUCT_ID_COLUMN}, inplace=True)
#     inputDF[Constants.TIMESTAMP_COLUMN] = inputDF[Constants.TIMESTAMP_COLUMN].dt.date
#     inputDF[Constants.REBUY_INTERVAL] = inputDF.groupby(by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN])[
#         Constants.TIMESTAMP_COLUMN].shift(-1)
#     # inputDF = inputDF[pd.notnull(inputDF[Constants.REBUY_INTERVAL])]
#     inputDF[Constants.REBUY_INTERVAL] = (
#             inputDF[Constants.REBUY_INTERVAL] - inputDF[Constants.TIMESTAMP_COLUMN]).dt.days
#     inputDF = inputDF.groupby(by=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN]).agg({
#         Constants.TIMESTAMP_COLUMN: [list, Constants.COUNT],
#         Constants.REBUY_INTERVAL: ["nunique", Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REBUY_DAY_COLUMN: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REBUY_MONTH_COLUMN: [Constants.MEAN, Constants.STANDARD_DEVIATION],
#         Constants.REBUY_DAY_OF_WEEK_COLUMN: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REBUY_WEEK_OF_MONTH_COLUMN: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REBUY_NO_OF_DAYS_REMAINING_COLUMN: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REBUY_NO_OF_DAYS_IN_MONTH_COLUMN: [Constants.STANDARD_DEVIATION, Constants.MEAN],
#         Constants.REMAINING_NUMBER_OF_WEEKDAYS: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.NUMBER_OF_WEEKDAYS: [Constants.STANDARD_DEVIATION, Constants.MEAN, list],
#         Constants.REMAINING_NUMBER_OF_WEEKS: [Constants.STANDARD_DEVIATION, Constants.MEAN],
#         Constants.MONTHS_DIFFERENCE: [Constants.STANDARD_DEVIATION, Constants.MEAN],
#     }).reset_index()
#     inputDF.columns = inputDF.columns.get_level_values(1) + inputDF.columns.get_level_values(0)
#     inputDF.rename(columns={"listreas_timestamp": Constants.REBUY_TIMESTAMP_COLUMN,
#                             "nuniqueinterval": Constants.REBUY_UNIQUE_INTERVALS_COLUMN,
#                             "stdinterval": Constants.REBUY_SD_INTERVALS_COLUMN,
#                             "meaninterval": Constants.REBUY_MEAN_INTERVALS_COLUMN,
#                             "stdday": Constants.REBUY_SD_DAY_COLUMN,
#                             "meanday": Constants.REBUY_MEAN_DAY_COLUMN,
#                             "meanmonth": Constants.REBUY_MEAN_MONTH_COLUMN,
#                             "stdmonth": Constants.REBUY_SD_MONTH_COLUMN,
#                             "stddayOfWeek": Constants.REBUY_SD_DAY_OF_WEEK_COLUMN,
#                             "meandayOfWeek": Constants.REBUY_MEAN_DAY_OF_WEEK_COLUMN,
#                             "stdweekOfMonth": Constants.REBUY_SD_WEEK_OF_MONTH_COLUMN,
#                             "meanweekOfMonth": Constants.REBUY_MEAN_WEEK_OF_MONTH_COLUMN,
#                             "countreas_timestamp": Constants.COUNT,
#                             "listinterval": Constants.REBUY_INTERVAL_LIST_COLUMN,
#                             "stdnoOfDaysRemaining": Constants.REBUY_SD_NO_OF_DAYS_REMAINING_COLUMN,
#                             "meannoOfDaysRemaining": Constants.REBUY_MEAN_NO_OF_DAYS_REMAINING_COLUMN,
#                             "stdnoOfDaysInMonth": Constants.REBUY_SD_NO_OF_DAYS_IN_MONTH_COLUMN,
#                             "meannoOfDaysInMonth": Constants.REBUY_MEAN_NO_OF_DAYS_IN_MONTH_COLUMN,
#                             "stdremainingNoOfWeekDays": Constants.REBUY_SD_NO_OF_WEEKDAYS_REMAINING_COLUMN,
#                             "meanremainingNoOfWeekDays": Constants.REBUY_MEAN_NO_OF_WEEKDAYS_REMAINING_COLUMN,
#                             "stdn_weekdays": Constants.REBUY_SD_N_WEEKDAY_COLUMN,
#                             "meann_weekdays": Constants.REBUY_MEAN_N_WEEKDAY_COLUMN,
#                             "meanremainingNumberOfWeeks": Constants.REBUY_MEAN_NO_OF_WEEKS_REMAINING_COLUMN,
#                             "stdremainingNumberOfWeeks": Constants.REBUY_SD_NO_OF_WEEKS_REMAINING_COLUMN,
#                             "stdmonthDiff": Constants.REBUY_SD_MONTH_DIFF_COLUMN,
#                             "meanmonthDiff": Constants.REBUY_MEAN_MONTH_DIFF_COLUMN,
#                             "listn_weekdays": Constants.REBUY_N_WEEKDAY_LIST_COLUMN,
#                             "listday": Constants.REBUY_DAY_LIST_COLUMN,
#                             "listdayOfWeek": Constants.REBUY_DAY_OF_WEEK_LIST_COLUMN,
#                             "listnoOfDaysRemaining": Constants.REBUY_NO_OF_DAYS_REMAINING_LIST_COLUMN,
#                             "listremainingNoOfWeekDays": Constants.REBUY_NO_OF_WEEK_DAYS_REMAINING_LIST_COLUMN,
#                             "listweekOfMonth": Constants.REBUY_WEEK_OF_MONTH_LIST_COLUMN
#                             }, inplace=True)
#     inputDF[Constants.REBUY_TIMESTAMP_COLUMN] = inputDF[Constants.REBUY_TIMESTAMP_COLUMN].apply(sorted)
#     cv_uniqueIntervalsDS = Rebuy.assign_cv_uniqueIntervalsDS(inputDF)
#     inputDF.drop(columns=[Constants.REBUY_INTERVAL_LIST_COLUMN], axis=1, inplace=True)
#     inputDF = inputDF.merge(cv_uniqueIntervalsDS, how='left',
#                             left_on=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN],
#                             right_on=[Constants.REBUY_USER_ID_COLUMN, Constants.REBUY_PRODUCT_ID_COLUMN]).drop(
#         [Constants.REBUY_USER_ID_COLUMN, Constants.REBUY_PRODUCT_ID_COLUMN], axis=1)
#     inputDF[Constants.REBUY_CV_DAY_COLUMN] = inputDF[Constants.REBUY_SD_DAY_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_DAY_COLUMN]
#     inputDF[Constants.REBUY_CV_MONTH_COLUMN] = inputDF[Constants.REBUY_SD_MONTH_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_MONTH_COLUMN]
#     inputDF[Constants.REBUY_CV_WEEK_OF_MONTH_COLUMN] = inputDF[Constants.REBUY_SD_WEEK_OF_MONTH_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_WEEK_OF_MONTH_COLUMN]
#     inputDF[Constants.REBUY_CV_DAY_OF_WEEK_COLUMN] = inputDF[Constants.REBUY_SD_DAY_OF_WEEK_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_DAY_OF_WEEK_COLUMN]
#     inputDF[Constants.REBUY_CV_INTERVALS_COLUMN] = inputDF[Constants.REBUY_SD_INTERVALS_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_INTERVALS_COLUMN]
#     inputDF[Constants.REBUY_CV_NO_OF_DAYS_REMAINING_COLUMN] = inputDF[
#                                                                   Constants.REBUY_SD_NO_OF_DAYS_REMAINING_COLUMN] / \
#                                                               inputDF[
#                                                                   Constants.REBUY_MEAN_NO_OF_DAYS_REMAINING_COLUMN]
#     inputDF[Constants.REBUY_CV_NO_OF_DAYS_IN_MONTH_COLUMN] = inputDF[
#                                                                  Constants.REBUY_SD_NO_OF_DAYS_IN_MONTH_COLUMN] / \
#                                                              inputDF[
#                                                                  Constants.REBUY_MEAN_NO_OF_DAYS_IN_MONTH_COLUMN]
#     inputDF[Constants.REBUY_CV_NO_OF_WEEK_DAYS_REMAINING_COLUMN] = inputDF[
#                                                                        Constants.REBUY_SD_NO_OF_WEEKDAYS_REMAINING_COLUMN] / \
#                                                                    inputDF[
#                                                                        Constants.REBUY_MEAN_NO_OF_WEEKDAYS_REMAINING_COLUMN]
#     inputDF[Constants.REBUY_CV_N_WEEKDAY_COLUMN] = inputDF[Constants.REBUY_SD_N_WEEKDAY_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_N_WEEKDAY_COLUMN]
#     inputDF[Constants.REBUY_CV_NO_OF_WEEKS_REMAINING_COLUMN] = inputDF[
#                                                                    Constants.REBUY_SD_NO_OF_WEEKS_REMAINING_COLUMN] / \
#                                                                inputDF[
#                                                                    Constants.REBUY_MEAN_NO_OF_WEEKS_REMAINING_COLUMN]
#     inputDF[Constants.REBUY_CV_MONTH_DIFF_COLUMN] = inputDF[Constants.REBUY_SD_MONTH_DIFF_COLUMN] / inputDF[
#         Constants.REBUY_MEAN_MONTH_DIFF_COLUMN]
#     inputDF[Constants.REBUY_INTERVAL_LIST_COLUMN_Length] = inputDF[Constants.REBUY_INTERVAL_LIST_COLUMN].str.len()
#     inputDF[Constants.REBUY_UNIQUE_COUNT_RATIO_COLUMN] = inputDF[Constants.REBUY_UNIQUE_INTERVALS_COLUMN] / inputDF[
#         Constants.REBUY_INTERVAL_LIST_COLUMN_Length]
#     groupedDF = inputDF.merge(countDS, how='left',
#                               left_on=[Constants.USER_ID_COLUMN, Constants.PRODUCT_ID_COLUMN],
#                               right_on=[Constants.REBUY_USER_ID_COLUMN, Constants.REBUY_PRODUCT_ID_COLUMN]).drop(
#         [Constants.REBUY_USER_ID_COLUMN, Constants.REBUY_PRODUCT_ID_COLUMN,
#          Constants.REBUY_INTERVAL_LIST_COLUMN_Length], axis=1)
#     groupedDF = groupedDF.fillna(0)
#     return groupedDF
#
#
# if __name__ == '__main__':
#     data = pd.read_csv("/Users/egappan-13795/Desktop/Features_REBUY.csv")
#     x = ['reas_user_id',
#          'reas_product_id',
#          'timestamplist',
#          'count',
#          'mean_intervals',
#          'mean_day',
#          'dayList',
#          'mean_month',
#          'mean_dayOfWeek',
#          'dayOfWeekList',
#          'mean_weekOfMonth',
#          'weekOfMonthList',
#          'mean_noOfDaysRemaining',
#          'noOfDaysRemainingList',
#          'mean_noOfDaysInMonth',
#          'sd_remainingNoOfWeekDays',
#          'mean_remainingNoOfWeekDays',
#          'remainingNoOfWeekDaysList',
#          'sd_n_weekday',
#          'mean_n_weekday',
#          'n_weekdayList',
#          'sd_remainingNoOfWeeks',
#          'mean_remainingNoOfWeeks',
#          'sd_monthDiff',
#          'mean_monthDiff',
#          'intervalList',
#          'cv_remainingNoOfWeeks']
#     data = data.drop(x, axis=1)
#     data = data.dropna()
#     X_train = data.drop(["target"], axis=1)
#     Y_train = data["target"]
#     X_train = np.nan_to_num(X_train, nan=0, posinf=0, neginf=0)
#     print(len(X_train))
#     print(len(Y_train))
#     logging.warning('Model Training initiated')
#     model = RandomForestClassifier()
#     model.fit(X_train, Y_train)
#     logging.warning('Model Training completed')
#     pickle.dump(model, open('RebuyGlobalModelPythonVersion.pkl', 'wb'))
#     loaded_model = pickle.load(open("RebuyGlobalModelPythonVersion.pkl", 'rb'))
#     print(loaded_model.__getstate__()['_sklearn_version'])
#     logging.warning('Model Saved')

if __name__ == '__main__':
    loaded_model = pickle.load(open("/Users/egappan-13795/Desktop/finalmodelenv/RebuyGlobalModelPythonVersion.pkl", 'rb'))
    print(loaded_model.__getstate__()['_sklearn_version'])


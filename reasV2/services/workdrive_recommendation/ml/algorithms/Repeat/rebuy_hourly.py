import numpy as np
import scipy.stats as stats
import pandas as pd

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat import Light_Repeat_Constants


def disect_list(l):
    q1 = []
    q2 = []
    q3 = []
    q4 = []
    q5 = []
    q6 = []
    f1, f2, f3, f4, f5 = 0, 0, 0, 0, 0
    for i in range(len(l)):
        if 4 >= l[i] > 0:
            q1.append(l[i])
        elif 4 < l[i] <= 8:
            q2.append(l[i])
        elif 8 < l[i] <= 12:
            q3.append(l[i])
        elif 12 < l[i] <= 16:
            q4.append(l[i])
        elif 16 < l[i] < 20:
            q5.append(l[i])
        elif 20 < l[i] <= 24:
            q6.append(l[i])
    return pd.Series([q1, q2, q3, q4, q5, q6])


def calc_prob(l, q):
    if not l:
        return pd.Series([0, 0, 0, 0])
    if q == 1:
        probability = []
        if len(set(l)) == 1:
            for i in range(1, 5):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(1, 5):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if q == 2:
        probability = []
        if len(set(l)) == 1:
            for i in range(5, 9):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(5, 9):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if q == 3:
        probability = []
        if len(set(l)) == 1:
            for i in range(9, 13):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(9, 13):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if q == 4:
        probability = []
        if len(set(l)) == 1:
            for i in range(13, 17):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(13, 17):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if q == 5:
        probability = []
        if len(set(l)) == 1:
            for i in range(17, 21):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(17, 21):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if q == 6:
        probability = []
        if len(set(l)) == 1:
            for i in range(21, 25):
                if i-1 <= list(set(l))[0] < i:
                    probability.append(1)
                else:
                    probability.append(0)
            return pd.Series(probability)
        params = stats.gamma.fit(l, floc=0, fscale=1)
        for i in range(21, 25):
            probability.append((stats.gamma.cdf(i, a=params[0], scale=params[2]) -
                                stats.gamma.cdf(i - 1, a=params[0], scale=params[2])))
    if np.isnan(probability).any():
        return pd.Series([0, 0, 0, 0])
    return pd.Series(probability)


def relu(l):
    for i in range(len(l)):
        if i < 0 or i == 0.0:
            l[i] = 0
    return l



def repeat_hourly(df):
    df["Day"] = df[Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(lambda x: x.day)
    # df = df.groupby(by=["file", "Day"]).filter(lambda x: len(x) > 1)
    df["hour"] = df[Light_Repeat_Constants.TIMESTAMP_COLUMN].apply(lambda x: x.hour + (x.minute / 60))
    df = df.groupby(by=[Light_Repeat_Constants.USER_ID_COLUMN, Light_Repeat_Constants.PRODUCT_ID_COLUMN]).agg({"hour": list}).reset_index()
    df[["12am-4am", "4am-8am", "8am-12pm", "12pm-4pm", "4pm-8pm", "8pm-12am"]] = df["hour"].apply(
        lambda x: disect_list(x))
    df[["1", "2", "3", "4"]] = df["12am-4am"].apply(lambda x: calc_prob(x, 1))
    df[["5", "6", "7", "8"]] = df["4am-8am"].apply(lambda x: calc_prob(x, 2))
    df[["9", "10", "11", "12"]] = df["8am-12pm"].apply(lambda x: calc_prob(x, 3))
    df[["13", "14", "15", "16"]] = df["12pm-4pm"].apply(lambda x: calc_prob(x, 4))
    df[["17", "18", "19", "20"]] = df["4pm-8pm"].apply(lambda x: calc_prob(x, 5))
    df[["21", "22", "23", "24"]] = df["8pm-12am"].apply(lambda x: calc_prob(x, 6))
    df.drop(["12am-4am", "4am-8am", "8am-12pm", "12pm-4pm", "4pm-8pm", "8pm-12am", "hour"], axis=1, inplace=True)
    df["Hours"] = df.values.tolist()
    df["Hours"] = df["Hours"].apply(lambda x: x[2:])
    df["Hours"] = df["Hours"].apply(lambda x: relu(x))
    return df[[Light_Repeat_Constants.USER_ID_COLUMN, Light_Repeat_Constants.PRODUCT_ID_COLUMN, "Hours"]]

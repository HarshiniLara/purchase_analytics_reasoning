import logging
import random
import time

import pandas as pd
from math import sqrt


def rolling_zscore(data):
    decay = 0.8
    data = data
    point = data[-1]
    avg = float(data[0])
    squared_average = float(data[0] ** 2)

    def add_to_history(point, average, sq_average):
        average = average * decay + point * (1 - decay)
        sq_average = sq_average * decay + (point ** 2) * (1 - decay)
        return average, sq_average

    def calculate_zscore(average, sq_average, value):
        std = round(sqrt(sq_average - avg ** 2))
        if std == 0:
            return value - average
        return (value - average) / std

    for points in data[:-1]:
        avg, squared_average = add_to_history(points, avg, squared_average)

    z_score = calculate_zscore(avg, squared_average, point)
    return z_score


def get_trending(df):
    try:
        logging.info("Enter into the Trending  method")
        logging.info("REAS :: WorkDrive :: Trending :: <initiated>")
        df = df.sort_values(by=["Timestamp"]).reset_index(drop="index")
        df["File_count"] = [1] * len(df)
        # df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit='s')
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.groupby(["File", pd.Grouper(key="Timestamp", freq="5min")]).count().unstack(
            fill_value=0).stack().reset_index()
        df = df.groupby('File')['File_count'].apply(list).reset_index(name='file_count_list')
        df['z_score'] = df.apply(lambda row: rolling_zscore(row['file_count_list']), axis=1)
        df = df.sort_values(by=["z_score"], ascending=False).reset_index(drop="index").iloc[0:10]
        logging.info("REAS :: WorkDrive :: Trending :: <completed>")
        return df[["File", "z_score"]]

    except Exception as e:
        logging.exception(f"Exception while running Trending :: {e}")
        return pd.DataFrame()


from datetime import datetime

l = []
for h in range(100000):
    for i in range(2):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(1, 4), 30)])
    for i in range(4):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(5, 9), 30)])
    for i in range(6):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(10, 14), 30)])
    for i in range(8):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(15, 19), 30)])
    for i in range(12):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(20, 24), 30)])
    for i in range(18):
        l.append(["Ega"+str(h), datetime(2023, 8, 11, 16, random.randint(25, 29), 30)])
    # for i in range(1):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(1, 4), 30)])
    # for i in range(0):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(5, 9), 30)])
    # for i in range(0):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(10, 14), 30)])
    # for i in range(1):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(15, 19), 30)])
    # for i in range(0):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(20, 24), 30)])
    # for i in range(1):
    #     l.append(["josh"+str(h), datetime(2023, 8, 11, 16, random.randint(25, 29), 30)])

df = pd.DataFrame(l, columns=["File", "Timestamp"])
start = time.time()
print(get_trending(df))
end = time.time()
print(end-start)

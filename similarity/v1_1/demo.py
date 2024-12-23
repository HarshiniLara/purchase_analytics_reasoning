import pandas as pd
from src.PurchaseAnalytics.similarity.v1_1.core.similarityEngine import SimilarityEngine
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.similarityInput import (
    SimilarityInput,
)
from tqdm import tqdm
import random
import string
import time


def main():
    # df = pd.read_csv('/Users/suriya-17060/Downloads/segmentation.csv')
    # col = 'index'
    # similarityInput = SimilarityInput()
    # similarityInput.setConfigId("1")
    # similarityInput.setDataset(
    #     dataFrame=df,
    #     uniqueColumn=col,
    # )

    # engine = SimilarityEngine()
    # model = engine.trainSimilarity(
    #     similarityInput=similarityInput,
    # )

    # similarityTestInput = SimilarityInput()
    # similarityTestInput.setConfigId("2")
    # similarityTestInput.setDataset(
    #     dataFrame=df,
    #     uniqueColumn=col,
    # )

    # similarityResultSet = engine.predictSimilarityBulk(
    #     similarityTestInput=similarityTestInput,
    #     similarityInput=similarityInput,
    #     model=model,
    #     kNearestNeighbors=10,
    # )
    # print(similarityResultSet)

    # df = pd.read_csv('/Users/suriya-17060/Downloads/segmentation.csv')
    # col = 'index'
    df = pd.read_csv("/Users/suriya-17060/Downloads/32343_Leads59.csv")
    col = "Lead ID"

    similarityInput = SimilarityInput()
    similarityInput.setConfigId("1")
    similarityInput.setDataset(
        dataFrame=df,
        uniqueColumn=col,
    )

    engine = SimilarityEngine()
    model, dataInfo = engine.trainSimilarity(
        similarityInput=similarityInput, enableInstantServing=True
    )

    # pred
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("2")
    similarityTestInput.setDataset(
        dataFrame=df.head(10),
        uniqueColumn=col,
    )

    # returns similar IDs with only similarity score
    similarityResultSet = engine.predictSimilarityBulk(
        similarityTestInput=similarityTestInput,
        dataInfo=dataInfo,
        model=model,
        kNearestNeighbors=10,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))

    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("3")
    similarityTestInput.setDataset(
        dataFrame=df.head(10),
        uniqueColumn=col,
    )

    # returns similar IDs with only similarity score for single record
    similarIDs = engine.predictSimilarityInstant(
        similarityTestInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        kNearestNeighbors=10,
    )

    print(similarIDs)
    for i in similarIDs:
        print(len(i["similarities"]))

    cp = [va["ID"] for va in similarIDs[0]["similarities"]]
    ttemp = (
        df.set_index(col)
        .loc[[va["ID"] for va in similarIDs[0]["similarities"]]]
        .reset_index(drop=True)
    )
    ttemp[col] = cp

    similarityNNInput = SimilarityInput()
    similarityNNInput.setConfigId("4")
    similarityNNInput.setDataset(
        # dataFrame=df[df['index'].isin(similarIDs[0])].reset_index(drop=True),
        # dataFrame=df.loc[[int(va['ID']) for va in similarIDs[0]['similarities']]].reset_index(drop=True),
        dataFrame=ttemp,
        uniqueColumn=col,
    )

    # returns only feature matching for single record
    similarityResultSet = engine.predictSimilarityReasoning(
        similarityTestInput=similarityTestInput,
        similarityNNInput=similarityNNInput,  # contains data of only similarIDs
        dataInfo=dataInfo,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))
    for i in similarityResultSet:
        for j in i["similarities"]:
            print(len(j["Feature Match"]))

    # add data
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("5")
    similarityTestInput.setDataset(
        dataFrame=df.head(6),
        uniqueColumn=col,
    )

    model = engine.addData(
        similarityInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        instantServing=True,
    )

    # pred
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("6")
    similarityTestInput.setDataset(
        dataFrame=df.head(10),
        uniqueColumn=col,
    )

    similarityResultSet = engine.predictSimilarityBulk(
        similarityTestInput=similarityTestInput,
        dataInfo=dataInfo,
        model=model,
        kNearestNeighbors=10,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))

    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("7")
    similarityTestInput.setDataset(
        dataFrame=df.head(1),
        uniqueColumn=col,
    )

    similarIDs = engine.predictSimilarityInstant(
        similarityTestInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        kNearestNeighbors=10,
    )

    print(similarIDs)
    for i in similarIDs:
        print(len(i["similarities"]))

    cp = [va["ID"] for va in similarIDs[0]["similarities"]]
    ttemp = (
        df.set_index(col)
        .loc[[va["ID"] for va in similarIDs[0]["similarities"]]]
        .reset_index(drop=True)
    )
    ttemp[col] = cp

    similarityNNInput = SimilarityInput()
    similarityNNInput.setConfigId("8")
    similarityNNInput.setDataset(
        # dataFrame=df[df['index'].isin(list(set(similarIDs[0])))].reset_index(drop=True),
        # dataFrame=df.loc[[int(va['ID']) for va in similarIDs[0]['similarities']]].reset_index(drop=True),
        dataFrame=ttemp,
        uniqueColumn=col,
    )

    similarityResultSet = engine.predictSimilarityReasoning(
        similarityTestInput=similarityTestInput,
        similarityNNInput=similarityNNInput,  # contains data of only similarIDs
        dataInfo=dataInfo,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))
    for i in similarityResultSet:
        for j in i["similarities"]:
            print(len(j["Feature Match"]))


def storeModel(dataset, row=None, col=None):
    uuCol = "Customer Name"
    ttemp = dataset[uuCol]
    dataset = (
        dataset.drop(uuCol, axis=1)
        .sample(col, axis=1)
        .sample(row)
        .reset_index(drop=True)
    )
    dataset[uuCol] = ttemp

    similarityInput = SimilarityInput()
    similarityInput.setConfigId("1")
    similarityInput.setDataset(
        dataFrame=dataset,
        uniqueColumn=uuCol,
    )

    engine = SimilarityEngine()
    model, dataInfo = engine.trainSimilarity(
        similarityInput=similarityInput, enableInstantServing=True
    )

    import pickle

    pickle.dump(dataInfo, open("/Users/suriya-17060/Downloads/dataInfo.pkl", "wb"))

    return dataInfo


def check():
    # dataset = pd.read_parquet('/Users/suriya-17060/Desktop/test_df.parquet')

    char_set = string.ascii_lowercase + string.ascii_uppercase + string.digits

    def str_time_prop(start, end, time_format, prop):
        stime = time.mktime(time.strptime(start, time_format))
        etime = time.mktime(time.strptime(end, time_format))
        ptime = stime + prop * (etime - stime)
        return time.strftime(time_format, time.localtime(ptime))

    def get_random_date(start="1/1/2020", end="1/1/2021"):
        return str_time_prop(start, end, "%d/%m/%Y", random.random())

    def get_random_string():
        return "".join(random.sample(char_set, random.randint(1, 7)))

    def getDataFrame(n_customers=100000, total_col=180, n_cus_att=80, nunique=20):
        n_cus_cat_att = n_cus_att
        n_cus_num_att = total_col - n_cus_cat_att
        unique_cus_cat_atts = []
        for i_0 in range(0, n_cus_cat_att):
            unique_cus_cat_atts.append(
                [get_random_string() for att in range(0, random.randrange(5, nunique))]
            )
            # unique_cus_cat_atts.append(
            #     [get_random_string() for att in range(0, nunique)]
            # )
        unique_cus_num_atts = [
            random.randint(1, 10000) for att in range(0, n_cus_num_att)
        ]
        customers = []
        for i_cus in range(0, n_customers):
            if i_cus % 10000 == 0:
                print(i_cus)
            temp_cus = [i_cus]
            temp_cus += [
                unique_cus_cat_atts[i_2][
                    random.randint(0, len(unique_cus_cat_atts[i_2]) - 1)
                ]
                for i_2 in range(0, n_cus_cat_att)
            ]
            temp_cus += [
                random.randint(0, unique_cus_num_atts[i_2])
                for i_2 in range(0, n_cus_num_att)
            ]
            customers.append(temp_cus)

        columns = (
            ["Customer Name"]
            + ["cat_" + str(i) for i in range(0, n_cus_cat_att)]
            + ["num_" + str(i) for i in range(0, n_cus_num_att)]
        )
        return pd.DataFrame(customers, columns=columns)

    # dataset = getDataFrame(300000, total_col=500, n_cus_att=500, nunique=30)

    # avg_size = 0
    # min_size = float('inf')
    # max_size = float('-inf')
    # range_val=10

    # # for val in tqdm(range(range_val), total=range_val):

    # # dataInfo = storeModel(dataset, 300000, 500)
    # similarityInput = SimilarityInput()
    # similarityInput.setConfigId("1")
    # similarityInput.setDataset(
    #     dataFrame=dataset,
    #     uniqueColumn="Customer Name",
    # )

    # engine = SimilarityEngine()
    # model, dataInfo = engine.trainSimilarity(
    #     similarityInput=similarityInput, enableInstantServing=True
    # )

    # import pickle
    # pickle.dump(dataInfo, open('/Users/suriya-17060/Downloads/dataInfo.pkl', 'wb'))

    # import os
    # size = os.path.getsize("/Users/suriya-17060/Downloads/dataInfo.pkl") / (1024 * 1024)
    # # import sys
    # # size = sys.getsizeof(dataInfo)
    # avg_size += size
    # min_size = min(min_size, size)
    # max_size = max(max_size, size)

    # # print(avg_size / range_val)
    # print(min_size)
    # print(max_size)

    df = getDataFrame(30000, total_col=500, n_cus_att=0, nunique=30)
    col = "Customer Name"

    similarityInput = SimilarityInput()
    similarityInput.setConfigId("1")
    similarityInput.setDataset(
        dataFrame=df,
        uniqueColumn=col,
    )

    engine = SimilarityEngine()
    model, dataInfo = engine.trainSimilarity(
        similarityInput=similarityInput, enableInstantServing=True
    )

    # pred
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("2")
    similarityTestInput.setDataset(
        dataFrame=df.head(10),
        uniqueColumn=col,
    )

    # returns similar IDs with only similarity score
    similarityResultSet = engine.predictSimilarityBulk(
        similarityTestInput=similarityTestInput,
        similarityInput=similarityInput,
        model=model,
        kNearestNeighbors=10,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))

    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("3")
    similarityTestInput.setDataset(
        dataFrame=df.head(1),
        uniqueColumn=col,
    )

    # returns similar IDs with only similarity score for single record
    similarIDs = engine.predictSimilarityInstant(
        similarityTestInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        kNearestNeighbors=10,
    )

    print(similarIDs)
    for i in similarIDs:
        print(len(i["similarities"]))

    cp = [va["ID"] for va in similarIDs[0]["similarities"]]
    ttemp = (
        df.set_index(col)
        .loc[[int(va["ID"]) for va in similarIDs[0]["similarities"]]]
        .reset_index(drop=True)
    )
    ttemp[col] = cp

    similarityNNInput = SimilarityInput()
    similarityNNInput.setConfigId("4")
    similarityNNInput.setDataset(
        # dataFrame=df[df['index'].isin(similarIDs[0])].reset_index(drop=True),
        # dataFrame=df.loc[[int(va['ID']) for va in similarIDs[0]['similarities']]].reset_index(drop=True),
        dataFrame=ttemp,
        uniqueColumn=col,
    )

    # returns only feature matching for single record
    similarityResultSet = engine.predictSimilarityReasoning(
        similarityTestInput=similarityTestInput,
        similarityNNInput=similarityNNInput,  # contains data of only similarIDs
        dataInfo=dataInfo,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))
    for i in similarityResultSet:
        for j in i["similarities"]:
            print(len(j["Feature Match"]))

    # add data
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("5")
    similarityTestInput.setDataset(
        dataFrame=df.head(6),
        uniqueColumn=col,
    )

    model = engine.addData(
        similarityInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        instantServing=True,
    )

    # pred
    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("6")
    similarityTestInput.setDataset(
        dataFrame=df.head(10),
        uniqueColumn=col,
    )

    similarityResultSet = engine.predictSimilarityBulk(
        similarityTestInput=similarityTestInput,
        similarityInput=similarityInput,
        model=model,
        kNearestNeighbors=10,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))

    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("7")
    similarityTestInput.setDataset(
        dataFrame=df.head(1),
        uniqueColumn=col,
    )

    similarIDs = engine.predictSimilarityInstant(
        similarityTestInput=similarityTestInput,
        model=model,
        dataInfo=dataInfo,
        kNearestNeighbors=10,
    )

    print(similarIDs)
    for i in similarIDs:
        print(len(i["similarities"]))

    cp = [va["ID"] for va in similarIDs[0]["similarities"]]
    ttemp = (
        df.set_index(col)
        .loc[[int(va["ID"]) for va in similarIDs[0]["similarities"]]]
        .reset_index(drop=True)
    )
    ttemp[col] = cp

    similarityNNInput = SimilarityInput()
    similarityNNInput.setConfigId("8")
    similarityNNInput.setDataset(
        # dataFrame=df[df['index'].isin(list(set(similarIDs[0])))].reset_index(drop=True),
        # dataFrame=df.loc[[int(va['ID']) for va in similarIDs[0]['similarities']]].reset_index(drop=True),
        dataFrame=ttemp,
        uniqueColumn=col,
    )

    similarityResultSet = engine.predictSimilarityReasoning(
        similarityTestInput=similarityTestInput,
        similarityNNInput=similarityNNInput,  # contains data of only similarIDs
        dataInfo=dataInfo,
    )

    print(similarityResultSet)
    for i in similarityResultSet:
        print(len(i["similarities"]))
    for i in similarityResultSet:
        for j in i["similarities"]:
            print(len(j["Feature Match"]))


if __name__ == "__main__":
    main()

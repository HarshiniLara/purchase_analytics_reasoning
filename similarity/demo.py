import pandas as pd 
from core.similarityEngine import SimilarityEngine
from src.PurchaseAnalytics.similarity.dataUtils.similarityInput import SimilarityInput


def test5():
    data = [
        # preprocesses data
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data.csv")
        #     .sample(n=10000)
        #     .reset_index(drop=True),
        #     "customerID",
        # ],
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data1.csv")
        #     .sample(n=10000)
        #     .reset_index(drop=True),
        #     "customerID",
        # ],
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data2.csv"),
        #     "customerID",
        # ],
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data3.csv"),
        #     "customerID",
        # ],
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data4.csv").head(50),
        #     "customerID",
        # ],
        # [
        #     pd.read_csv("/Users/suriya-pt5583/Downloads/preprocessed_data5.csv"),
        #     "customerID",
        # ],
        #
        # [
        #     pd.read_parquet("/Users/suriya-pt5583/Downloads/newTraining.parquet")
        #     .sample(n=10000)
        #     .reset_index(drop=True),
        #     "Customer Name",
        # ],
        # [
        #     pd.read_parquet("/Users/suriya-17060/Desktop/first/Downloads/customers100000.parquet")
        #     .sample(n=10000)
        #     .reset_index(drop=True),
        #     "Customer Name",
        # ],


        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/training_data.csv"
        #     ),
        #     "contactid",
        # ],
        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/Contacts60.csv"
        #     ),
        #     "Contact ID",
        # ],
        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/training_data1.csv"
        #     ).head(50),
        #     "CUSTOMMODULE14_ID",
        # ],
        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/ExtensionDetails.csv"
        #     ),
        #     "EXTENSION_UUID",
        # ],
        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/training_data2.parquet"
        #     ),
        #     "LEADID",
        # ],
        [
            pd.read_csv('/Users/suriya-17060/Downloads/32343_Leads59.csv'),
            "Lead ID"
        ],
        # [
        #     pd.read_parquet(
        #         "/Users/suriya-17060/Desktop/first/Downloads/training_data3.csv"
        #     ),
        #     "LEADID",
        # ],
        # [
        #     pd.read_parquet("load_test_df.parquet").head(1000),
        #     "Customer Name",
        # ],
    ]

    for value in data:
        # similarityInput = SimilarityInput()
        # similarityInput.setConfigId("1")
        # similarityInput.setDataset(
        #     dataFrame=value[0],
        #     uniqueColumn=value[1],
        # )
        #
        # engine = SimilarityEngine()
        # model = engine.trainSimilarity(
        #     algorithm="hnsw",  # todo: scoring-hnsw-addData,
        #     similarityInput=similarityInput,
        #     storeData=True,
        #     preprocessed=False,
        # )
        #
        # similarityInputNew = SimilarityInput()
        # similarityInputNew.setConfigId("2")
        # similarityInputNew.setDataset(
        #     dataFrame=value[0].sample(6).reset_index(drop=True),
        #     uniqueColumn=value[1],
        # )
        #
        # model = engine.addData(similarityInput=similarityInputNew, model=model)
        #
        # similarityTestInput = SimilarityInput()
        # similarityTestInput.setConfigId("3")
        # similarityTestInput.setDataset(
        #     dataFrame=pd.DataFrame(value[0][value[1]]).head(5),
        #     # dataFrame=value[0],
        #     uniqueColumn=value[1],
        # )
        #
        # # similarityResultSet = engine.predictSimilarity(
        # #     similarityTestInput=similarityTestInput,
        # #     similarityInput=similarityInput,
        # #     model=model,
        # #     kNearestNeighbors=10,
        # #     returnScoring=True,
        # # )
        # similarityResultSet = engine.predictSimilarity(
        #     similarityTestInput=similarityTestInput,
        #     model=model,
        #     kNearestNeighbors=2,
        #     returnScoring=False,  # check with True once
        # )
        #
        # print(similarityResultSet)
        # print("Done")
        # # saveJson(
        # #     "similarityResultSet.json",
        # #     similarityResultSet,
        # # )

        # basic
        similarityInput = SimilarityInput()
        similarityInput.setConfigId("1")
        similarityInput.setDataset(
            dataFrame=value[0],
            uniqueColumn=value[1],
        )

        engine = SimilarityEngine()
        model = engine.trainSimilarity(
            similarityInput=similarityInput,
        )

        similarityTestInput = SimilarityInput()
        similarityTestInput.setConfigId("2")
        similarityTestInput.setDataset(
            dataFrame=value[0],
            uniqueColumn=value[1],
        )
        print(value[0].values[:5])

        similarityResultSet = engine.predictSimilarity(
            similarityTestInput=similarityTestInput,
            similarityInput=similarityInput,
            model=model,
            kNearestNeighbors=10,
        )
        print(similarityResultSet)
        print("Done")


def main():
    similarityInput = SimilarityInput()
    similarityInput.setConfigId("1")
    similarityInput.setDataset(
        dataFrame=pd.DataFrame,
        uniqueColumn="Customer ID",
    )

    engine = SimilarityEngine()
    model = engine.trainSimilarity(
        similarityInput=similarityInput,
    )

    similarityTestInput = SimilarityInput()
    similarityTestInput.setConfigId("2")
    similarityTestInput.setDataset(
        dataFrame=pd.DataFrame,
        uniqueColumn="Customer ID",
    )

    similarityResultSet = engine.predictSimilarity(
        similarityTestInput=similarityTestInput,
        similarityInput=similarityInput,
        model=model,
        kNearestNeighbors=10,
    )


if __name__ == "__main__":
    test5()

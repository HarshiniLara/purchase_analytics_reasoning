import time
import gc
import math
import numpy as np
from src.PurchaseAnalytics.similarity.dataUtils.similarityInput import SimilarityInput
from src.PurchaseAnalytics.similarity.dataUtils.config import Constants
from src.PurchaseAnalytics.similarity.dataUtils.scoreFeatures import ScoreFeatures
from src.PurchaseAnalytics.similarity.modelUtils.logger import Logger
from src.PurchaseAnalytics.similarity.modelUtils.model import SimilarityModel


class SimilarityEngine:
    LOGGER = Logger("SimilarityEngine")

    def __init__(
        self,
    ):
        pass

    def trainSimilarity(
        self, similarityInput, storeData=False, preprocessed=False, algorithm="hnsw"
    ):
        try:
            if similarityInput is not None:
                if similarityInput.getDataset() is not None:
                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Model Training Started for ID: {}-".format(
                            similarityInput.getConfigId()
                        )
                    )

                    model = SimilarityModel()
                    model.setInput(similarityInput=similarityInput)

                    similarityOutput = model.train(storeData, preprocessed, algorithm)

                    gc.collect()

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Model Trained for ID: {}-".format(
                            similarityInput.getConfigId()
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityInput.getConfigId()
                        )
                    )

                    return similarityOutput

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: trainSimilarity :: similarityInput Dataframe is Null for ID: {}-".format(
                        similarityInput.getConfigId()
                    )
                )
                return None

            self.LOGGER.getLogger().info(
                "similarity :: core :: SimilarityEngine :: trainSimilarity :: similarityInput is NULL for ID: {}-".format(
                    similarityInput.getConfigId()
                )
            )
            return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: trainSimilarity :: Error Occurred for ID: {}: {}".format(
                    similarityInput.getConfigId(), e
                ),
            )
            return None

    def predictSimilarity(
        self,
        similarityTestInput,
        similarityInput=None,
        model=None,
        kNearestNeighbors=10,
        returnScoring=True,
    ):
        try:
            if similarityTestInput is not None:
                if similarityTestInput.getDataset() is not None:
                    uniqueId = similarityTestInput.getConfigId()
                    dataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColumn = similarityTestInput.getDataset().getUniqueColumn()

                    if model.isDataStored():
                        similarityInput = SimilarityInput()
                        similarityInput.setConfigId("")
                        similarityInput.setDataset(
                            dataFrame=model.getDataFrame(),
                            uniqueColumn=uniqueColumn,
                        )
                        similarityInput.setDescriptionMap(model.getDescriptionMap())
                        dataset = model.getDataFrame(ids=dataset[uniqueColumn].values)
                        similarityTestInput.setDataset(dataset, uniqueColumn)

                    elif similarityInput is None:
                        raise Exception(
                            "Training Data is not provided, If need to store data use storeData=True in training config"
                        )

                    if kNearestNeighbors > len(
                        similarityInput.getDataset().getDataFrame()
                    ):
                        kNearestNeighbors = (
                            len(similarityInput.getDataset().getDataFrame()) - 1
                        )

                    Constants.NEAREST_NEIGHBOURS = kNearestNeighbors

                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarity :: -Model Prediction Started for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    modelPred = SimilarityModel()

                    similarityOutput = modelPred.predict(
                        uniqueId=uniqueId,
                        dataset=dataset,
                        column=similarityInput.getDataset().getDataFrame().columns,
                        uniqueColumn=uniqueColumn,
                        descriptionMap=similarityInput.getDescriptionMap(),
                        model=model,
                        kNearestNeighbors=kNearestNeighbors,
                    )

                    gc.collect()

                    featureScores, userScores = None, None

                    if returnScoring:
                        if model.isDataStored():
                            raise Exception(
                                "Cannot return Scoring as data is stored, try setting storeData=False, and input data during Prediction"
                            )

                        featureScores = self.scoreFeatures(
                            algorithm=model.getAlgorithm(),
                            similarityInput=similarityInput,
                            similarityTestInput=similarityTestInput,
                            similarRecords=similarityOutput,
                        )

                        userScores = self.scoreUsers(
                            algorithm=model.getAlgorithm(),
                            similarityInput=similarityInput,
                            similarityTestInput=similarityTestInput,
                            similarRecords=similarityOutput,
                        )

                    else:
                        if model.getAlgorithm() != "hnsw":
                            raise Exception(
                                "Cannot return Scoring as algorithm is not hnsw, try setting algorithm='hnsw'"
                            )
                        similarityOutput = self.getIDs(
                            similarityInput=similarityInput,
                            similarityTestInput=similarityTestInput,
                            similarityOutput=similarityOutput,
                        )

                    similarityResultSet = self.getResultSet(
                        uniqueId,
                        returnScoring,
                        similarityOutput,
                        featureScores,
                        userScores,
                    )

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarity :: -Model Prediction Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarity :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return similarityResultSet

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: predictSimilarity :: similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: predictSimilarity :: Error Occurred for ID: {}: {}".format(
                    similarityInput.getConfigId(), e
                ),
            )
            return None

    def addData(self, similarityInput, model):
        try:
            if similarityInput is not None:
                if similarityInput.getDataset is not None:
                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Add Data Started-"
                    )

                    model_ = SimilarityModel()
                    model_.setInput(similarityInput)

                    model = model_.addData(
                        uniqueId=similarityInput.getConfigId(),
                        uniqueColumn=similarityInput.getDataset().getUniqueColumn(),
                        dataset=similarityInput.getDataset().getDataFrame(),
                        descriptionMap=model.getDescriptionMap(),
                        model=model,
                    )

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Added Data-"
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Time Taken {}".format(
                            endTime - startTime
                        )
                    )

                    return model

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: addData :: similarityInput is Null"
                )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: addData :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    def getIDs(self, similarityInput, similarityTestInput, similarityOutput):
        try:
            if (similarityInput is not None) and (similarityTestInput is not None):
                if (similarityInput.getDataset() is not None) and (
                    similarityTestInput.getDataset() is not None
                ):
                    trainDataset = (
                        similarityInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueCol = similarityInput.getDataset().getUniqueColumn()
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()

                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getIDs :: -ID Lookup Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    scoreResult = ScoreFeatures().getIDs(
                        trainDataset=trainDataset,
                        uniqueCol=uniqueCol,
                        testDataset=testDataset,
                        uniqueColTest=uniqueColTest,
                        nearestNeighbors=similarityOutput,
                        configID=similarityTestInput.getConfigId(),
                    )

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getIDs :: -ID Lookup Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getIDs :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return scoreResult

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: getIDs :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: getIDs :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def scoreFeatures(
        self, algorithm, similarityInput, similarityTestInput, similarRecords
    ):
        try:
            if (similarityInput is not None) and (similarityTestInput is not None):
                if (similarityInput.getDataset() is not None) and (
                    similarityTestInput.getDataset() is not None
                ):
                    trainDataset = (
                        similarityInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueCol = similarityInput.getDataset().getUniqueColumn()
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()
                    descriptionMap = similarityInput.getDescriptionMap()

                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Feature Scoring Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    scoreResult = []
                    columns = ScoreFeatures().getColumns(
                        trainDataset, testDataset, descriptionMap
                    )
                    uniqueColumn = None
                    if algorithm != "hnsw":
                        uniqueColumn = trainDataset[uniqueCol]
                        trainDataset.drop(columns=uniqueCol, axis=1, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="records")
                    else:
                        trainDataset.set_index(uniqueCol, inplace=True)
                        # testDataset.set_index(uniqueCol, drop=False, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="index")

                    list_df = np.array_split(
                        testDataset, math.ceil(len(testDataset) / 1e4)
                    )
                    for df in list_df:
                        innerStartTime = time.time()

                        scoreResultGen = ScoreFeatures().scoreFeatures(
                            columns=columns,
                            uniqueColumn=uniqueColumn,
                            originalDtype=originalDtype,
                            algorithm=algorithm,
                            trainDataset=trainDataset,
                            uniqueCol=uniqueCol,
                            testDataset=df,
                            uniqueColTest=uniqueColTest,
                            descriptionMap=descriptionMap,
                            nearestNeighbors=similarRecords,
                            configID=similarityTestInput.getConfigId(),
                        )

                        tempResult = [None] * len(df)
                        for i, val in enumerate(scoreResultGen):
                            tempResult[i] = tuple(val)
                        scoreResult.extend(tempResult)

                        self.LOGGER.getLogger().info(
                            "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Feature Scoring Chunk Time Taken: {}-".format(
                                time.time() - innerStartTime
                            )
                        )

                        gc.collect()

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Feature Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return {
                        str(x): y
                        for (x, y) in zip(testDataset[uniqueColTest], scoreResult)
                    }

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: scoreFeatures :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: scoreFeatures :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def scoreUsers(
        self, algorithm, similarityInput, similarityTestInput, similarRecords
    ):
        try:
            if (similarityInput is not None) and (similarityTestInput is not None):
                if (similarityInput.getDataset() is not None) and (
                    similarityTestInput.getDataset() is not None
                ):
                    trainDataset = (
                        similarityInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueCol = similarityInput.getDataset().getUniqueColumn()
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()
                    descriptionMap = similarityInput.getDescriptionMap()

                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -User Scoring Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    scoreResult = []
                    columns = ScoreFeatures().getColumns(
                        trainDataset, testDataset, descriptionMap
                    )
                    noOfNeighbours = (
                        Constants.NEAREST_NEIGHBOURS
                        if Constants.NEAREST_NEIGHBOURS > 0
                        else 0
                    )
                    uniqueColumn = None
                    if algorithm != "hnsw":
                        uniqueColumn = trainDataset[uniqueCol]
                        trainDataset.drop(columns=uniqueCol, axis=1, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="records")
                    else:
                        trainDataset.set_index(uniqueCol, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="index")

                    list_df = np.array_split(
                        testDataset, math.ceil(len(testDataset) / 1e4)
                    )
                    for df in list_df:
                        innerStartTime = time.time()

                        scoreResultGen = ScoreFeatures().scoreUsers(
                            columns=columns,
                            uniqueColumn=uniqueColumn,
                            originalDtype=originalDtype,
                            noOfNeighbours=noOfNeighbours,
                            algorithm=algorithm,
                            trainDataset=trainDataset,
                            uniqueCol=uniqueCol,
                            testDataset=df,
                            uniqueColTest=uniqueColTest,
                            descriptionMap=descriptionMap,
                            nearestNeighbors=similarRecords,
                            configID=similarityTestInput.getConfigId(),
                        )

                        tempResult = [None] * len(df)
                        for i, val in enumerate(scoreResultGen):
                            tempResult[i] = tuple(val)
                        scoreResult.extend(tempResult)

                        self.LOGGER.getLogger().info(
                            "similarity :: core :: SimilarityEngine :: scoreFeatures :: -User Scoring Chunk Time Taken: {}-".format(
                                time.time() - innerStartTime
                            )
                        )

                        gc.collect()

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -User Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return {
                        str(x): y
                        for (x, y) in zip(testDataset[uniqueColTest], scoreResult)
                    }

                self.LOGGER.getLogger().info(
                    "similarity :: core :: SimilarityEngine :: scoreUsers :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: scoreUsers :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def getResultSet(
        self, uniqueID, returnScoring, similarityOutput, featureScores, userScores
    ):
        try:
            if returnScoring:
                if (featureScores is not None) and (userScores is not None):
                    resultSet = []
                    startTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Started for ID: {}-".format(
                            uniqueID
                        )
                    )

                    try:
                        for id, scores in userScores.items():
                            result = []
                            for idx, (id_, score) in enumerate(scores):
                                if (
                                    score >= 0.1
                                    and len(featureScores[id][idx][1]["fields"]) >= 1
                                ):
                                    temp_ = {
                                        "ID": str(id_),
                                        "Similarity Score": score,
                                        "Feature Match": {
                                            field: value
                                            for (field, value) in featureScores[id][
                                                idx
                                            ][1]["fields"].items()
                                            if value != ""
                                        },
                                    }
                                    result.append(temp_)

                            if len(result) > 0:
                                resultSet.append(
                                    {"ID": str(id), "similarities": result}
                                )
                    except Exception as e:
                        self.LOGGER.getLogger().exception(
                            "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred in processing ID {}: {}".format(
                                uniqueID, e
                            ),
                        )
                        return None

                    endTime = time.time()
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Completed for ID: {}-".format(
                            uniqueID
                        )
                    )
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, uniqueID
                        )
                    )

                    return resultSet

                else:
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: FeatureScores or UserScores is Null for ID: {}-".format(
                            uniqueID
                        )
                    )
                    return None

            else:
                if similarityOutput is not None:
                    return similarityOutput

                else:
                    self.LOGGER.getLogger().info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -similarityOutput is Empty for ID: {}-".format(
                            uniqueID
                        )
                    )
                return None

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred for ID: {}: {}".format(
                    uniqueID, e
                ),
            )
            return None

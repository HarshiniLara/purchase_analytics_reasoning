import time
import gc
import math
import logging
import numpy as np
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.similarityInput import (
    SimilarityInput,
)
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.config import Constants
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.scoreFeatures import ScoreFeatures
from src.PurchaseAnalytics.similarity.v1_1.modelUtils.model import SimilarityModel

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.DEBUG,
)


class SimilarityEngine:
    LOGGER = logging.getLogger("SimilarityEngine")

    def __init__(
        self,
    ):
        self.__kNearestNeighbors = Constants.NEAREST_NEIGHBOURS

    def trainSimilarity(
        self,
        similarityInput,
        storeData=False,
        preprocessed=False,
        algorithm="hnsw",
        enableInstantServing=False,
    ):
        try:
            if similarityInput is not None:
                if similarityInput.getDataset() is not None:
                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Model Training Started for ID: {}-".format(
                            similarityInput.getConfigId()
                        )
                    )

                    model = SimilarityModel()
                    model.setInput(similarityInput=similarityInput)

                    if enableInstantServing:
                        similarityOutput, dataInfo = model.train(
                            storeData, preprocessed, algorithm, enableInstantServing
                        )

                        gc.collect()

                        endTime = time.time()
                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Model Trained for ID: {}-".format(
                                similarityInput.getConfigId()
                            )
                        )
                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Time Taken {} for ID: {}".format(
                                endTime - startTime, similarityInput.getConfigId()
                            )
                        )

                        return similarityOutput, dataInfo

                    else:
                        similarityOutput = model.train(
                            storeData, preprocessed, algorithm, enableInstantServing
                        )

                        gc.collect()

                        endTime = time.time()
                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Model Trained for ID: {}-".format(
                                similarityInput.getConfigId()
                            )
                        )
                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: trainSimilarity :: -Time Taken {} for ID: {}".format(
                                endTime - startTime, similarityInput.getConfigId()
                            )
                        )

                        return similarityOutput

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: trainSimilarity :: similarityInput Dataframe is Null for ID: {}-".format(
                        similarityInput.getConfigId()
                    )
                )
                return None

            self.LOGGER.info(
                "similarity :: core :: SimilarityEngine :: trainSimilarity :: similarityInput is NULL for ID: {}-".format(
                    similarityInput.getConfigId()
                )
            )
            return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: trainSimilarity :: Error Occurred for ID: {}: {}".format(
                    similarityInput.getConfigId(), e
                ),
            )
            return None

    def predictSimilarityBulk(
        self,
        similarityTestInput,
        dataInfo,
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

                    if kNearestNeighbors > model.getModel().get_model().element_count:
                        self.__kNearestNeighbors = model.getModel().get_model().element_count
                        kNearestNeighbors = self.__kNearestNeighbors - 1
                    else:
                        self.__kNearestNeighbors = kNearestNeighbors + 1

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityBulk :: -Model Prediction Started for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    modelPred = SimilarityModel()
                    status, dataset = modelPred.convertDtypes(
                        dataset, dataInfo.getDescriptionMap()
                    )

                    status, similarityOutput = modelPred.predict(
                        uniqueId=uniqueId,
                        dataset=dataset,
                        column=dataInfo.getDescriptionMap().keys(),
                        uniqueColumn=uniqueColumn,
                        descriptionMap=dataInfo.getDescriptionMap(),
                        model=model,
                        kNearestNeighbors=kNearestNeighbors,
                    )

                    gc.collect()

                    featureScores, userScores = None, None

                    # featureScores = self.scoreFeatures(
                    #     algorithm=model.getAlgorithm(),
                    #     similarityInput=similarityInput,
                    #     similarityTestInput=similarityTestInput,
                    #     similarRecords=similarityOutput,
                    # )

                    userScores = self.scoreUsers(
                        algorithm=model.getAlgorithm(),
                        dataInfo=dataInfo,
                        similarityTestInput=similarityTestInput,
                        similarRecords=similarityOutput,
                    )

                    similarityResultSet = self.getResultSet(
                        uniqueId,
                        returnScoring,
                        similarityOutput,
                        featureScores,
                        userScores,
                    )

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityBulk :: -Model Prediction Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityBulk :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return similarityResultSet

            self.LOGGER.info(
                "similarity :: core :: SimilarityEngine :: predictSimilarityBulk :: similarityTestInput is Null for ID: {}-".format(
                    similarityTestInput.getConfigId()
                )
            )
            return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: predictSimilarityBulk :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def predictSimilarityInstant(
        self,
        similarityTestInput,
        dataInfo,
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

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityInstant :: -Model Prediction Started for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    modelPred = SimilarityModel()
                    status, dataset = modelPred.convertDtypes(
                        dataset, dataInfo.getDescriptionMap()
                    )

                    if status is not None:
                        return status, None

                    # kNearestNeighbors += 1
                    if kNearestNeighbors > model.getModel().get_model().element_count:
                        self.__kNearestNeighbors = model.getModel().get_model().element_count
                        kNearestNeighbors = self.__kNearestNeighbors - 1
                    else:
                        self.__kNearestNeighbors = kNearestNeighbors + 1

                    status, similarityOutput = modelPred.predict(
                        uniqueId=uniqueId,
                        dataset=dataset,
                        column=dataInfo.getDescriptionMap().keys(),
                        uniqueColumn=uniqueColumn,
                        descriptionMap=dataInfo.getDescriptionMap(),
                        model=model,
                        kNearestNeighbors=kNearestNeighbors,
                    )

                    if status is not None:
                        return status, None

                    gc.collect()

                    if len(dataset) <= 1:
                        userScores = self.scoreUsersInstant(
                            similarityOutput=similarityOutput,
                            similarityTestInput=similarityTestInput,
                            dataInfo=dataInfo,
                        )

                        similarityResultSet = self.getResultSet(
                            uniqueId,
                            returnScoring=True,
                            similarityOutput=similarityOutput,
                            featureScores=None,
                            userScores=userScores,
                        )

                    else:
                        similarityResultSet = self.predictSimilarityBulk(
                            similarityTestInput=similarityTestInput,
                            dataInfo=dataInfo,
                            model=model,
                            kNearestNeighbors=10,
                        )

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityInstant :: -Model Prediction Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityInstant :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return None, similarityResultSet

            self.LOGGER.info(
                "similarity :: core :: SimilarityEngine :: predictSimilarityInstant :: similarityTestInput is Null for ID: {}-".format(
                    similarityTestInput.getConfigId()
                )
            )
            return None, None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: predictSimilarityInstant :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None, None

    def predictSimilarityReasoning(
        self,
        similarityTestInput,
        similarityNNInput,
        dataInfo,
    ):
        try:
            if similarityTestInput is not None and similarityNNInput is not None:
                if (
                    similarityTestInput.getDataset() is not None
                    and similarityNNInput.getDataset() is not None
                ):
                    uniqueId = similarityTestInput.getConfigId()

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityReasoning :: -Model Prediction Started for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    # self.__kNearestNeighbors = Constants.NEAREST_NEIGHBOURS + 1

                    status, featureScores = self.scoreFeaturesInstant(
                        similarityNNInput=similarityNNInput,
                        similarityTestInput=similarityTestInput,
                        dataInfo=dataInfo,
                    )
                    if status is not None:
                        return status, None

                    similarityResultSet = self.getResultSet(
                        uniqueId,
                        returnScoring=True,
                        similarityOutput=None,
                        featureScores=featureScores,
                        userScores=None,
                    )

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityReasoning :: -Model Prediction Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: predictSimilarityReasoning :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return None, similarityResultSet

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: predictSimilarityReasoning :: similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None, None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: predictSimilarityReasoning :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None, None

    def addData(self, similarityInput, model, instantServing=False, dataInfo=None):
        try:
            if similarityInput is not None:
                if similarityInput.getDataset is not None:
                    uniqueId = similarityInput.getConfigId()
                    dataset = (
                        similarityInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColumn = similarityInput.getDataset().getUniqueColumn()

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Add Data Started-"
                    )

                    model_ = SimilarityModel()
                    model_.setInput(similarityInput)
                    status, dataset = model_.convertDtypes(
                        dataset, dataInfo.getDescriptionMap()
                    )

                    if status is not None:
                        return status, None

                    if not instantServing:
                        status, model = model_.addData(
                            uniqueId=uniqueId,
                            uniqueColumn=uniqueColumn,
                            dataset=dataset,
                            columns=model.getColumns(),
                            descriptionMap=model.getDescriptionMap(),
                            model=model,
                            instantServing=instantServing,
                        )
                    else:
                        status, model = model_.addData(
                            uniqueId=uniqueId,
                            uniqueColumn=uniqueColumn,
                            dataset=dataset,
                            columns=dataInfo.getColumns(),
                            descriptionMap=dataInfo.getDescriptionMap(),
                            model=model,
                            instantServing=instantServing,
                        )

                    if status is not None:
                        return status, None

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Added Data-"
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: addData :: -Time Taken {}".format(
                            endTime - startTime
                        )
                    )

                    return None, model

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: addData :: similarityInput is Null"
                )
                return None, None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: addData :: Error Occurred: {}".format(
                    e
                ),
            )
            return None, None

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
                    self.LOGGER.info(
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
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getIDs :: -ID Lookup Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getIDs :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return scoreResult

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: getIDs :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.exception(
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
                    self.LOGGER.info(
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

                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Feature Scoring Chunk Time Taken: {}-".format(
                                time.time() - innerStartTime
                            )
                        )

                        gc.collect()

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Feature Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreFeatures :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return {
                        str(x): y
                        for (x, y) in zip(testDataset[uniqueColTest], scoreResult)
                    }

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: scoreFeatures :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: scoreFeatures :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def scoreUsers(self, algorithm, dataInfo, similarityTestInput, similarRecords):
        try:
            if similarityTestInput is not None:
                if similarityTestInput.getDataset() is not None:
                    uniqueCol = dataInfo.getUniqueColumn()
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()
                    descriptionMap = dataInfo.getDescriptionMap()

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -User Scoring Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    scoreResult = []
                    noOfNeighbours = (
                        self.__kNearestNeighbors if self.__kNearestNeighbors > 0 else 0
                    )

                    list_df = np.array_split(
                        testDataset, math.ceil(len(testDataset) / 1e4)
                    )
                    for df in list_df:
                        innerStartTime = time.time()

                        scoreResultGen = ScoreFeatures().scoreUsers(
                            noOfNeighbours=noOfNeighbours,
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

                        self.LOGGER.info(
                            "similarity :: core :: SimilarityEngine :: scoreUsers :: -User Scoring Chunk Time Taken: {}-".format(
                                time.time() - innerStartTime
                            )
                        )

                        gc.collect()

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -User Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsers :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return {
                        str(x): y
                        for (x, y) in zip(testDataset[uniqueColTest], scoreResult)
                    }

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: scoreUsers :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: scoreUsers :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None

    def scoreFeaturesInstant(
        self,
        similarityNNInput,
        similarityTestInput,
        dataInfo,
    ):
        try:
            if (similarityNNInput is not None) and (similarityTestInput is not None):
                if (similarityNNInput.getDataset() is not None) and (
                    similarityTestInput.getDataset() is not None
                ):
                    trainDataset = (
                        similarityNNInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueCol = similarityNNInput.getDataset().getUniqueColumn()
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()
                    descriptionMap = dataInfo.getDescriptionMap()

                    modelPred = SimilarityModel()
                    status, trainDataset = modelPred.convertDtypes(
                        trainDataset, dataInfo.getDescriptionMap()
                    )
                    if status is not None:
                        return status, None

                    status, testDataset = modelPred.convertDtypes(
                        testDataset, dataInfo.getDescriptionMap()
                    )
                    if status is not None:
                        return status, None

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreFeaturesInstant :: -Feature Scoring Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    columns = ScoreFeatures().getColumns(
                        trainDataset, testDataset, descriptionMap
                    )
                    neighbors = trainDataset[uniqueCol].values

                    uniqueColumn = None
                    if dataInfo.getAlgorithm() != "hnsw":
                        uniqueColumn = trainDataset[uniqueCol]
                        trainDataset.drop(columns=uniqueCol, axis=1, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="records")
                    else:
                        trainDataset.set_index(uniqueCol, inplace=True)
                        originalDtype = trainDataset.dtypes
                        trainDataset = trainDataset.to_dict(orient="index")

                    scoreResultGen = ScoreFeatures().scoreFeaturesInstant(
                        columns=columns,
                        uniqueColumn=uniqueColumn,
                        originalDtype=originalDtype,
                        neighbors=neighbors,
                        algorithm=dataInfo.getAlgorithm(),
                        trainDataset=trainDataset,
                        uniqueCol=uniqueCol,
                        testDataset=testDataset,
                        uniqueColTest=uniqueColTest,
                        descriptionMap=descriptionMap,
                        configID=similarityTestInput.getConfigId(),
                    )

                    gc.collect()

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreFeaturesInstant :: -Feature Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreFeaturesInstant :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return None, {str(testDataset[uniqueColTest][0]): scoreResultGen}

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: scoreFeaturesInstant :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None, None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: scoreFeaturesInstant :: Error Occurred for ID: {}: {}".format(
                    similarityTestInput.getConfigId(), e
                ),
            )
            return None, None

    def scoreUsersInstant(self, similarityOutput, similarityTestInput, dataInfo):
        try:
            if (similarityOutput is not None) and (similarityTestInput is not None):
                if similarityTestInput.getDataset() is not None:
                    testDataset = (
                        similarityTestInput.getDataset().getDataFrame().copy(deep=True)
                    )
                    uniqueColTest = similarityTestInput.getDataset().getUniqueColumn()
                    descriptionMap = dataInfo.getDescriptionMap()

                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsersInstant :: -User Scoring Initiated for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )

                    noOfNeighbours = self.__kNearestNeighbors

                    scoreResultGen = ScoreFeatures().scoreUsersInstant(
                        nearestNeighbors=similarityOutput,
                        noOfNeighbours=noOfNeighbours,
                        testDataset=testDataset,
                        uniqueColTest=uniqueColTest,
                        descriptionMap=descriptionMap,
                        configID=similarityTestInput.getConfigId(),
                    )

                    gc.collect()

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsersInstant :: -User Scoring Completed for ID: {}-".format(
                            similarityTestInput.getConfigId()
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: scoreUsersInstant :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, similarityTestInput.getConfigId()
                        )
                    )

                    return {str(testDataset[uniqueColTest][0]): scoreResultGen}

                self.LOGGER.info(
                    "similarity :: core :: SimilarityEngine :: scoreUsersInstant :: similarityInput and similarityTestInput is Null for ID: {}-".format(
                        similarityTestInput.getConfigId()
                    )
                )
                return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: scoreUsersInstant :: Error Occurred for ID: {}: {}".format(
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
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Started for ID: {}-".format(
                            uniqueID
                        )
                    )

                    try:
                        for ID, scores in userScores.items():
                            result = []
                            for idx, (id_, score) in enumerate(scores):
                                if (
                                    str(ID) != str(id_)
                                    and score >= 0.1
                                    and featureScores[ID] is not None
                                    and len(featureScores[ID][idx][1]["fields"]) >= 1
                                ):
                                    temp_ = {
                                        "ID": str(id_),
                                        "Similarity Score": score,
                                        "Feature Match": {
                                            field: value
                                            for (field, value) in featureScores[ID][
                                                idx
                                            ][1]["fields"].items()
                                            if value != ""
                                        },
                                    }
                                    result.append(temp_)

                            while len(result) > self.__kNearestNeighbors - 1:
                                del result[-1]

                            if len(result) > 0:
                                resultSet.append(
                                    {"ID": str(ID), "similarities": result}
                                )
                    except Exception as e:
                        self.LOGGER.exception(
                            "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred in processing ID {}: {}".format(
                                uniqueID, e
                            ),
                        )
                        return None

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Completed for ID: {}-".format(
                            uniqueID
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, uniqueID
                        )
                    )

                    return resultSet

                elif (featureScores is None) and (userScores is not None):
                    resultSet = []
                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Started for ID: {}-".format(
                            uniqueID
                        )
                    )

                    try:
                        for ID, scores in userScores.items():
                            result = []
                            for idx, (id_, score) in enumerate(scores):
                                if str(ID) != str(id_) and score >= 0.1:
                                    temp_ = {
                                        "ID": str(id_),
                                        "Similarity Score": score,
                                    }
                                    result.append(temp_)

                            while len(result) > self.__kNearestNeighbors - 1:
                                del result[-1]

                            if len(result) > 0:
                                resultSet.append(
                                    {"ID": str(ID), "similarities": result}
                                )
                    except Exception as e:
                        self.LOGGER.exception(
                            "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred in processing ID {}: {}".format(
                                uniqueID, e
                            ),
                        )
                        return None

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Completed for ID: {}-".format(
                            uniqueID
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, uniqueID
                        )
                    )

                    return resultSet

                elif (featureScores is not None) and (userScores is None):
                    resultSet = []
                    startTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Started for ID: {}-".format(
                            uniqueID
                        )
                    )

                    try:
                        for ID, featureMatch in featureScores.items():
                            result = []
                            for idx, (id_, featureMatch) in enumerate(featureMatch):
                                if (
                                    str(ID) != str(id_)
                                    and featureScores[ID] is not None
                                    and len(featureScores[ID][idx][1]["fields"]) >= 1
                                ):
                                    temp_ = {
                                        "ID": str(id_),
                                        "Feature Match": {
                                            field: value
                                            for (field, value) in featureScores[ID][
                                                idx
                                            ][1]["fields"].items()
                                            if value != ""
                                        },
                                    }
                                    result.append(temp_)

                            while len(result) > self.__kNearestNeighbors - 1:
                                del result[-1]

                            if len(result) > 0:
                                resultSet.append(
                                    {"ID": str(ID), "similarities": result}
                                )
                    except Exception as e:
                        self.LOGGER.exception(
                            "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred in processing ID {}: {}".format(
                                uniqueID, e
                            ),
                        )
                        return None

                    endTime = time.time()
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -ResultSet Processing Completed for ID: {}-".format(
                            uniqueID
                        )
                    )
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -Time Taken {} for ID: {}".format(
                            endTime - startTime, uniqueID
                        )
                    )

                    return resultSet

                else:
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: FeatureScores and UserScores is Null for ID: {}-".format(
                            uniqueID
                        )
                    )
                    return None

            else:
                if similarityOutput is not None:
                    return similarityOutput

                else:
                    self.LOGGER.info(
                        "similarity :: core :: SimilarityEngine :: getResultSet :: -similarityOutput is Empty for ID: {}-".format(
                            uniqueID
                        )
                    )
                return None

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: core :: SimilarityEngine :: getResultSet :: Error Occurred for ID: {}: {}".format(
                    uniqueID, e
                ),
            )
            return None

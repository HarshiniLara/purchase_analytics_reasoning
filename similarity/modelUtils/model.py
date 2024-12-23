# import sys
#
# sys.path.insert(1, "NumericAnalytics/src/")
#
import time

from sklearn.neighbors import BallTree, KDTree
from src.PurchaseAnalytics.commons.ANN.hnsw import HNSW
from src.PurchaseAnalytics.similarity.dataUtils.config import Constants
from src.PurchaseAnalytics.similarity.modelUtils.logger import Logger
from src.PurchaseAnalytics.similarity.modelUtils.pipeline import Pipeline
from src.PurchaseAnalytics.similarity.modelUtils.storeModel import Model


class SimilarityModel:
    LOGGER = Logger("SimilarityModelHelper")
    __similarityInput = None

    def __init__(
        self,
    ):
        pass

    def setInput(self, similarityInput):
        self.__similarityInput = similarityInput

    def sort(self, k, l):
        value = [(x, z) for (z, x) in zip(k, l)]
        value = sorted(value)

        return [(str(x), y) for (x, y) in value]

    def processData(self, dataset, configID):
        return Pipeline.processData(dataset=dataset, configID=configID)

    def processTestData(self, dataset, descriptionMap, configID):
        return Pipeline.processTestData(
            dataset=dataset, descriptionMap=descriptionMap, configID=configID
        )

    def processOutput(self, dataset, uniqueColName, neighbours, distances):
        uniqueColId = dataset.columns.get_loc(uniqueColName)
        return {
            dataset.iloc[i, uniqueColId]: list(zip([str(x) for x in l], k))
            for i, (k, l) in enumerate(zip(neighbours, distances))
        }

    def columnMatching(self, dataset, columns):
        columns_ = dataset.columns
        for col in columns:
            if col not in columns_:
                return False
        return True

    def saveModelData(
        self,
        model,
        algorithm,
        dataset=None,
        uniqueColumn=None,
        descriptionMap=None,
        preprocessed=None,
    ):
        model = Model(
            model=model,
            algorithm=algorithm,
            dataFrame=dataset,
            uniqueColumn=uniqueColumn,
            descriptionMap=descriptionMap,
            preprocessed=preprocessed,
        )
        return model

    def train(self, storeData, preprocessed, algorithm):
        try:
            dataset = self.__similarityInput.getDataset().getDataFrame().copy(deep=True)
            uniqueColumn = self.__similarityInput.getDataset().getUniqueColumn()
            columns = dataset.drop(uniqueColumn, axis=1).columns
            descriptionMap = None

            if not preprocessed:
                dataset, descriptionMap = self.processData(
                    dataset=dataset, configID=self.__similarityInput.getConfigId()
                )
                self.__similarityInput.setDescriptionMap(descriptionMap)

            if dataset is None or len(dataset) < 2:
                self.LOGGER.getLogger().info(
                    "similarity :: modelUtils :: SimilarityModel :: train :: <Empty or Less Data> Dataset is not valid for process: {}".format(
                        self.__similarityInput.getConfigId()
                    )
                )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: train :: Training Started for ID: {}".format(
                    self.__similarityInput.getConfigId()
                )
            )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: train :: Train Records count preprocessed: {}, Train Fields count preprocessed: {}, for ID: {}".format(
                    len(dataset),
                    len(dataset.columns),
                    self.__similarityInput.getConfigId(),
                )
            )

            if (
                len(dataset.drop(uniqueColumn, axis=1).columns) == 0
                or len(dataset.drop(uniqueColumn, axis=1)) == 0
            ):
                raise Exception(
                    "DataFrame is empty or all fields are invalid for the model to process"
                )

            if algorithm == "balltree":
                model = BallTree(dataset.drop(uniqueColumn, axis=1))

                if not model:
                    self.LOGGER.getLogger().info(
                        "similarity :: modelUtils :: SimilarityModel :: train :: Training Failed: {}".format(
                            self.__similarityInput.getConfigId()
                        )
                    )

            elif algorithm == "kdtree":
                model = KDTree(dataset.drop(uniqueColumn, axis=1))

                if not model:
                    self.LOGGER.getLogger().info(
                        "similarity :: modelUtils :: SimilarityModel :: train :: Training Failed: {}".format(
                            self.__similarityInput.getConfigId()
                        )
                    )
            else:
                model = HNSW()
                trainingResult = model.fit(
                    df=dataset,
                    max_limit=Constants.MAX_LIMIT_MODEL,
                    unique_field_name=uniqueColumn,
                    distance_metric=Constants.DISTANCE_METRIC,  # euclidean distance metric
                )

                if not trainingResult:
                    self.LOGGER.getLogger().info(
                        "similarity :: modelUtils :: SimilarityModel :: train :: Training Failed: {}".format(
                            self.__similarityInput.getConfigId()
                        )
                    )

            if storeData:
                model = self.saveModelData(
                    model=model,
                    algorithm=algorithm,
                    dataset=dataset,
                    uniqueColumn=uniqueColumn,
                    descriptionMap=descriptionMap,
                    preprocessed=preprocessed,
                )
            else:
                model = self.saveModelData(
                    model=model, algorithm=algorithm, preprocessed=preprocessed
                )

            return model

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: modelUtils :: SimilarityModel :: train :: Error Occurred for ID: {}: {}".format(
                    self.__similarityInput.getConfigId(), e
                ),
            )
            return None

    def predict(
        self,
        uniqueId,
        dataset,
        column,
        uniqueColumn,
        descriptionMap,
        model,
        kNearestNeighbors=5,
    ):
        try:
            if dataset is None or len(dataset) < 2:
                self.LOGGER.getLogger().info(
                    "similarity :: modelUtils :: SimilarityModel :: predict :: <Empty or Less Data> Dataset has less records for processing: {}".format(
                        uniqueId
                    )
                )

            if model.isDataStored():
                if not self.columnMatching(dataset, model.getColumns()):
                    self.LOGGER.getLogger().exception(
                        "similarity :: modelUtils :: SimilarityModel :: predict :: <Invalid Data> Prediction dataset dimension does not match the Training data: {}".format(
                            uniqueId
                        )
                    )
                    return None
            else:
                if not model.isDataPreprocessed():
                    dataset = self.processTestData(
                        dataset=dataset.copy(deep=True),
                        descriptionMap=descriptionMap,
                        configID=uniqueId,
                    )

            if dataset is None:
                self.LOGGER.getLogger().info(
                    "similarity :: modelUtils :: SimilarityModel :: predict :: <Invalid Data> Dataset doesn't match the trained dataset: {}".format(
                        uniqueId
                    )
                )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: predict :: Prediction Started for ID: {}".format(
                    uniqueId
                )
            )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: predict :: Test Records count preprocessed: {}, Test Fields count preprocessed: {}, for ID: {}".format(
                    len(dataset), len(dataset.columns), uniqueId
                )
            )

            if (
                len(dataset.drop(uniqueColumn, axis=1).columns) == 0
                or len(dataset.drop(uniqueColumn, axis=1)) == 0
            ):
                raise Exception(
                    "DataFrame is empty or all fields are invalid for the model to process"
                )

            startTime = time.time()

            if model.getAlgorithm() != "hnsw":
                distances, neighbours = model.getModel().query(
                    dataset.drop(uniqueColumn, axis=1), k=kNearestNeighbors + 1
                )

            else:
                neighbours, distances = model.getModel().kneighbours(
                    df=dataset, k=kNearestNeighbors + 1
                )

            endTime = time.time()

            result = self.processOutput(
                dataset=dataset.copy(deep=True),
                uniqueColName=uniqueColumn,
                neighbours=list(neighbours),
                distances=list(distances),
            )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: predict :: Prediction Done for ID: {}".format(
                    uniqueId
                )
            )
            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: predict :: -Time Taken {} for ID: {}".format(
                    endTime - startTime, uniqueId
                )
            )

            return result

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: modelUtils :: SimilarityModel :: predict :: Error Occurred for ID: {}: {}".format(
                    uniqueId, e
                ),
            )
            return None

    def addData(self, uniqueId, uniqueColumn, dataset, descriptionMap, model):
        try:
            if model.getAlgorithm() != "hnsw":
                raise Exception(
                    "similarity :: modelUtils :: SimilarityModel :: addData :: Cannot add data in {} model, choose 'hnsw' model : {}".format(
                        model.getAlgorithm(), str(uniqueId)
                    )
                )

            if dataset is None or len(dataset) < 2:
                self.LOGGER.getLogger().info(
                    "similarity :: modelUtils :: SimilarityModel :: addData :: <Empty or Less Data> Dataset has less records for processing: {}".format(
                        uniqueId
                    )
                )

            if model.isDataStored():
                if not model.isDataPreprocessed():
                    dataset = self.processTestData(
                        dataset=dataset.copy(deep=True),
                        descriptionMap=descriptionMap,
                        configID=uniqueId,
                    )

                if not self.columnMatching(dataset, model.getColumns()):
                    self.LOGGER.getLogger().exception(
                        "similarity :: modelUtils :: SimilarityModel :: addData :: <Invalid Data> Prediction dataset dimension does not match the Training data: {}".format(
                            uniqueId
                        )
                    )
                    return None

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: addData :: Adding Data Started for ID: {}".format(
                    uniqueId
                )
            )

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: addData :: Additional Data Records count preprocessed: {}, Additional Data Fields count preprocessed: {}, for ID: {}".format(
                    len(dataset), len(dataset.columns), uniqueId
                )
            )

            if len(dataset.drop(uniqueColumn, axis=1)) == 0:
                raise Exception("DataFrame is empty")

            startTime = time.time()

            model.updateData(uniqueColumn=uniqueColumn, dataFrame=dataset)
            model.getModel().add_data(df=dataset)

            endTime = time.time()

            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: addData :: Additional Data Added for ID: {}".format(
                    uniqueId
                )
            )
            self.LOGGER.getLogger().info(
                "similarity :: modelUtils :: SimilarityModel :: addData :: -Time Taken {} for ID: {}".format(
                    endTime - startTime, uniqueId
                )
            )

            return model

        except Exception as e:
            self.LOGGER.getLogger().exception(
                "similarity :: modelUtils :: SimilarityModel :: predict :: Error Occurred for ID: {}: {}".format(
                    uniqueId, e
                ),
            )
            return None

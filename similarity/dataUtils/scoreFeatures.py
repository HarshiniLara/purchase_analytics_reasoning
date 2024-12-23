from bisect import bisect_left
import math
import numpy as np

from src.PurchaseAnalytics.similarity.modelUtils.distanceMeasures import (
    NumericalSimilarity,
)
from src.PurchaseAnalytics.similarity.modelUtils.logger import Logger

from src.PurchaseAnalytics.similarity.dataUtils.config import Constants


class ScoreFeatures:
    def __init__(
        self,
    ):
        super()

    def calculateDistance(self, first, second, type="euclidean"):
        if (math.isnan(first) or first in ["None", "nan", np.nan, float("nan")]) or (
            math.isnan(second) or second in ["None", "nan", np.nan, float("nan")]
        ):
            return 0

        metric = NumericalSimilarity()

        if type == "euclidean":
            dist = metric.euclideanDistance([first], [second])
            dist = dist if dist < 1 else 1
            dist = dist if dist > 0 else 0
            return 1 - dist if 1 - dist > 0 else 0

        return None

    def compareBins(self, first, second, bins, scaler):
        if (math.isnan(first) or first in ["None", "nan", np.nan, float("nan")]) or (
            math.isnan(second) or second in ["None", "nan", np.nan, float("nan")]
        ):
            return ""

        def get_bin_value(value):
            idx = bisect_left(bins, value)
            if idx <= 0:
                return int(bins[0])
            elif idx >= len(bins):
                return int(bins[-1])
            return int(bins[idx - 1])

        first_bin = (get_bin_value(first), get_bin_value(second))
        second_bin = (get_bin_value(second), get_bin_value(second))

        return first_bin if first_bin == second_bin else ""

    def getColumns(self, trainDataset, testDataset, descriptionMap):
        columns = []
        for col in descriptionMap.keys():
            if descriptionMap[col].getIsValid():
                columns.append(col)
            else:
                trainDataset.drop(columns=[col], axis=1, inplace=True)
                testDataset.drop(columns=[col], axis=1, inplace=True)
        return columns

    def fillNa(self, dataset, descriptionMap):
        columns = dataset.columns
        for col in columns:
            if col == Constants.USER_ID_COLUMN:
                continue

            dtype = descriptionMap[col]

            if dtype == "category" or dtype == "object":
                dataset[col].fillna(dataset[col].mode()[0], inplace=True)
            else:
                dataset[col].fillna(dataset[col].median(), inplace=True)

        return dataset

    def scaleNum(self, columns, dataset, descriptionMap):
        for col in columns:
            if col == Constants.USER_ID_COLUMN:
                continue

            if not descriptionMap[col].getIsValid():
                dataset.drop(col, axis=1, inplace=True)
                continue

            dtype = descriptionMap[col].getDataType()

            if dtype != "category" and dtype != "object":
                scaler = descriptionMap[col].getPartitions()[1]
                dataset[col] = scaler.transform(dataset[[col]])

                min_, max_ = descriptionMap[col].getPartitions()[2]
                dataset[col] = (dataset[col] - min_) / (max_ - min_)

        return dataset

    def getRanges(self, dataset, descriptionMap):
        ranges = {}

        for col, values in descriptionMap.items():
            if col == Constants.USER_ID_COLUMN:
                continue

            if not descriptionMap[col].getIsValid():
                continue

            dtype = descriptionMap[col].getDataType()

            if dtype != "category" and dtype != "object":
                ranges[col] = (dataset[col].min(), dataset[col].max())

        return ranges

    def getIDs(
        self,
        trainDataset,
        uniqueCol,
        testDataset,
        uniqueColTest,
        nearestNeighbors,
        configID,
    ):
        LOGGER = Logger("Pipeline :: Score Features")
        try:
            LOGGER.getLogger().info(
                "similarity :: dataUtils :: ScoreFeatures :: getIDs :: ID Lookup Started for ID: {}".format(
                    configID
                )
            )

            result = {}
            uniqueColumn = trainDataset[uniqueCol]
            for id, neighbors in nearestNeighbors.items():
                result[id] = [
                    nearestNeighbors[id][i][1] for i in range(1, len(neighbors))
                ]

            return result

        except Exception as e:
            LOGGER.getLogger().exception(
                "similarity :: dataUtils :: ScoreFeatures :: getIDs :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    def scoreFeatures(
        self,
        columns,
        uniqueColumn,
        originalDtype,
        algorithm,
        trainDataset,
        uniqueCol,
        testDataset,
        uniqueColTest,
        descriptionMap,
        nearestNeighbors,
        configID,
    ):
        LOGGER = Logger("Pipeline :: Score Features")
        try:
            LOGGER.getLogger().info(
                "similarity :: dataUtils :: ScoreFeatures :: scoreFeatures :: Feature Scoring Started for ID: {}".format(
                    configID
                )
            )

            DfLen = len(testDataset)
            testDataset = testDataset.to_dict()

            for idx, id in testDataset[uniqueColTest].items():
                neighbors = [
                    nearestNeighbors[id][i][1]
                    for i in range(1, len(nearestNeighbors[id]))
                ]

                if algorithm != "hnsw":
                    neighbors = [uniqueColumn[i] for i in neighbors]

                tempDict = {col: "" for col in columns}
                fieldValues = [tempDict.copy() for _ in range(len(neighbors))]

                neighborsLen = len(fieldValues)
                for col in columns:
                    if col == Constants.USER_ID_COLUMN:
                        continue

                    dtype = descriptionMap[col].getDataType()
                    if dtype != "category" and dtype != "object":
                        bin = descriptionMap[col].getPartitions()[0]
                        scaler = descriptionMap[col].getPartitions()[1]
                        bin = [float(x) for x in bin]

                        if trainDataset is not None:
                            valueTest = testDataset[col][idx]

                            for fidx, fval in enumerate(neighbors):
                                x = trainDataset[fval][col]
                                # x = trainDataset.loc[fidx, col]
                                fieldValues[fidx][col] = str(
                                    self.compareBins(valueTest, x, bin, scaler)
                                )

                    elif dtype == "category" or dtype == "object":
                        if trainDataset is not None:
                            if originalDtype[col].name not in ["category", "object"]:
                                valueTest = testDataset[col][idx]

                                for fidx, fval in enumerate(neighbors):
                                    x = trainDataset[fval][col]
                                    # x = trainDataset.loc[fidx, col]
                                    fieldValues[fidx][col] = (
                                        str(int(x))
                                        if (
                                            not math.isnan(x)
                                            and x
                                            not in ["None", "nan", np.nan, float("nan")]
                                        )
                                        and (
                                            not math.isnan(valueTest)
                                            and valueTest
                                            not in ["None", "nan", np.nan, float("nan")]
                                        )
                                        and valueTest == x
                                        else ""
                                    )
                            else:
                                valueTest = str(testDataset[col][idx]).strip().lower()

                                for fidx, fval in enumerate(neighbors):
                                    x = str(trainDataset[fval][col]).lower()
                                    # x = str(trainDataset.loc[fidx, col]).lower()
                                    fieldValues[fidx][col] = (
                                        str(x)
                                        if (
                                            x
                                            not in ["none", "nan", np.nan, float("nan")]
                                        )
                                        and (
                                            valueTest
                                            not in ["none", "nan", np.nan, float("nan")]
                                        )
                                        and valueTest == x.strip()
                                        else ""
                                    )

                result = []
                result_iter = iter(fieldValues)
                for i in neighbors:
                    y = next(result_iter)
                    result.append((i, {"fields": y}))

                yield result

                del result_iter
                del result
                del tempDict
                del fieldValues
                del neighbors

        except Exception as e:
            LOGGER.getLogger().exception(
                "similarity :: dataUtils :: ScoreFeatures :: scoreFeatures :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    def scoreUsers(
        self,
        columns,
        uniqueColumn,
        originalDtype,
        noOfNeighbours,
        algorithm,
        trainDataset,
        uniqueCol,
        testDataset,
        uniqueColTest,
        descriptionMap,
        nearestNeighbors,
        configID,
    ):
        LOGGER = Logger("Pipeline :: Score Users")
        try:
            LOGGER.getLogger().info(
                "similarity :: dataUtils :: ScoreFeatures :: scoreUsers :: User Scoring Started for ID: {}".format(
                    configID
                )
            )

            DfLen = len(testDataset)
            testDataset = testDataset.to_dict()

            for idx, id in testDataset[uniqueColTest].items():
                neighbors = [
                    nearestNeighbors[id][i][1]
                    for i in range(1, len(nearestNeighbors[id]))
                ]

                if algorithm != "hnsw":
                    neighbors = [uniqueColumn[i] for i in neighbors]

                tempDict = {col: "" for col in columns}
                toCompareRecords = [tempDict.copy() for _ in range(len(neighbors))]

                neighborsLen = len(toCompareRecords)
                for col in columns:
                    if col == Constants.USER_ID_COLUMN:
                        continue

                    dtype = descriptionMap[col].getDataType()
                    if dtype != "category" and dtype != "object":
                        if id is not None and testDataset[col][idx] == np.nan:
                            for fidx, fval in enumerate(neighbors):
                                toCompareRecords[fidx][col] = "(,)"
                            continue

                        value = testDataset[col][idx]

                        for fidx, fval in enumerate(neighbors):
                            x = trainDataset[fval][col]
                            # x = trainDataset.loc[fidx, col]
                            toCompareRecords[fidx][col] = self.calculateDistance(
                                value, x, type="euclidean"
                            )

                    elif dtype == "category" or dtype == "object":
                        if id is not None and (
                            testDataset[col][idx]
                            in ["None", "nan", np.nan, float("nan")]
                        ):
                            for fidx, fval in enumerate(neighbors):
                                toCompareRecords[fidx][col] = 0
                            continue

                        if originalDtype[col].name not in ["category", "object"]:
                            value = testDataset[col][idx]
                            for fidx, fval in enumerate(neighbors):
                                x = trainDataset[fval][col]
                                # x = trainDataset.loc[fidx, col]
                                toCompareRecords[fidx][col] = (
                                    1
                                    if (
                                        not math.isnan(x)
                                        and x
                                        not in ["None", "nan", np.nan, float("nan")]
                                    )
                                    and (
                                        not math.isnan(value)
                                        and value
                                        not in ["None", "nan", np.nan, float("nan")]
                                    )
                                    and value == x
                                    else 0
                                )
                        else:
                            value = str(testDataset[col][idx]).strip().lower()
                            for fidx, fval in enumerate(neighbors):
                                x = str(trainDataset[fval][col]).lower()
                                # x = str(trainDataset.loc[fidx, col]).lower()
                                toCompareRecords[fidx][col] = (
                                    1
                                    if (x not in ["none", "nan", np.nan, float("nan")])
                                    and (
                                        value
                                        not in ["none", "nan", np.nan, float("nan")]
                                    )
                                    and value == x.strip()
                                    else 0
                                )

                values = np.array(
                    [list(record.values()) for record in toCompareRecords]
                )
                rank = np.arange(noOfNeighbours - 1, -1, -1) / noOfNeighbours
                values = np.sum(values, axis=1)
                values = values / len(columns)
                values = np.where(
                    values == 0, 0, (values + np.maximum(rank, values)) / 2
                )
                values = np.round(values, 2)
                values = values.tolist()

                result = []
                result_iter = iter(values)
                for i in neighbors:
                    y = next(result_iter)
                    # yield (i, y)
                    result.append((i, y))

                yield result

                del result_iter
                del result
                del tempDict
                del toCompareRecords
                del neighbors
 

        except Exception as e:
            LOGGER.getLogger().exception(
                "similarity :: dataUtils :: ScoreFeatures :: scoreUsers : Error Occurred: {}".format(
                    e
                ),
            )
            return None

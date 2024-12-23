import sys
import math

import numpy as np
import pandas as pd
import logging
from pandas.api.types import is_datetime64_any_dtype as is_datetime
import bisect
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.columnDescription import (
    ColumnDescription,
)
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.config import Constants

from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import (
    # MaxAbsScaler,
    MinMaxScaler,
    # Normalizer,
    # PowerTransformer,
    LabelEncoder,
    OneHotEncoder,
    # QuantileTransformer,
    # RobustScaler,
    # StandardScaler,
)


class Pipeline:
    LOGGER = logging.getLogger("Pipeline")

    def __init__(self):
        super()

    def numericBinning(self, dataset, colName):
        try:
            median_value = dataset[colName].median(skipna=True)
            if math.isnan(median_value) or median_value in [
                "None",
                "nan",
                np.nan,
            ]:
                dataset[colName].fillna(0, inplace=True)
            else:
                dataset[colName].fillna(
                    dataset[colName].median(skipna=True), inplace=True
                )

            data, cutBin = pd.qcut(
                dataset[colName].unique(),
                q=Constants.NUMERIC_BIN_SIZE,
                labels=[i for i in range(Constants.NUMERIC_BIN_SIZE)],
                retbins=True,
            )

            return dataset, data, cutBin, median_value

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: numericBinning :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    def scaler(
        self,
        dataset,
        colName,
        type="standard",
        scaler=None,
        range=(0, 1),
        imputer_value=0,
    ):
        try:
            min_, max_ = range
            dataset[colName].fillna(imputer_value, inplace=True)

            if scaler is None:
                if type == "standard":
                    scaler = StandardScaler()
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

                elif type == "minmax":
                    percentileValue = Constants.PERCENTILE_VALUES
                    min_ = np.percentile(dataset[colName].unique(), percentileValue[0])
                    max_ = np.percentile(dataset[colName].unique(), percentileValue[1])
                    Constants.MIN_MAX_RANGE = (min_, max_)
                    scaler = MinMaxScaler(feature_range=Constants.MIN_MAX_RANGE)
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])
                    dataset[colName] = (dataset[colName] - min_) / (max_ - min_)

                elif type == "robust":
                    scaler = RobustScaler()
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

                elif type == "quantile":
                    scaler = QuantileTransformer(output_distribution="uniform")
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

                elif type == "power":
                    scaler = PowerTransformer()
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

                elif type == "normalize":
                    scaler = Normalizer()
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

                elif type == "maxabs":
                    scaler = MaxAbsScaler()
                    dataset[colName] = scaler.fit_transform(dataset[[colName]])

            else:
                dataset[colName] = scaler.transform(dataset[[colName]])
                dataset[colName] = (dataset[colName] - min_) / (max_ - min_)

            return dataset, scaler, (min_, max_)

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: scaler :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    def getMaxDistance(self, emb, metric="euclidean"):
        emb = np.array(emb)
        mean = np.mean(emb, axis=0)
        distances = np.linalg.norm(emb - mean, axis=1)
        indices = np.argsort(distances)[::-1]

        if len(emb) <= 5:
            ppair_dist = pairwise_distances(emb[indices], metric=metric)
        else:
            ppair_dist = pairwise_distances(
                emb[indices[: min(50, math.ceil(len(emb) * 0.4))]], metric=metric
            )

        first, second, distance = 0, 0, float("-inf")
        for i, val in enumerate(ppair_dist):
            if val[np.argmax(val)] > distance:
                first, second = i, np.argmax(val)
                distance = val[np.argmax(val)]

        return first, second, distance

    def categoryEncoder(self, dataset, colName, unique_value_count, under_unique=False):
        try:
            mode_value = dataset[colName].mode()[0]
            if mode_value in ["None", "nan", np.nan]:
                dataset[colName].fillna("", inplace=True)
            else:
                dataset[colName].fillna(dataset[colName].mode()[0], inplace=True)

            # if dataset[colName].dtype.name not in ["category", "object"]:
            #     dataset[colName] = dataset[colName].astype("Int64")
            dataset[colName] = dataset[colName].astype(str)

            OHEncoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            if not under_unique:
                LEncoder = {
                    val: i + 1 for i, val in enumerate(set(dataset[colName].values))
                }
                dataset[colName] = dataset[colName].map(LEncoder)
            else:
                top_cats = (
                    dataset[colName].value_counts().nlargest(unique_value_count).index
                )
                LEncoder = {
                    val: i + 1 if val in top_cats else unique_value_count + 1
                    for i, val in enumerate(set(dataset[colName].values))
                }
                dataset[colName] = dataset[colName].map(LEncoder)

            encoded_df = OHEncoder.fit_transform(
                dataset[colName].values.ravel().reshape(-1, 1)
            )
            encoded_df = pd.DataFrame(encoded_df)

            if under_unique:
                column = np.where(OHEncoder.categories_[0] == unique_value_count + 1)[0]
                if len(column):
                    encoded_df = encoded_df.drop(
                        columns=column[0],
                        axis=1,
                    )

            encoded_df.columns = [
                colName + "_" + str(i) for i in range(len(encoded_df.columns))
            ]

            dataset.drop(colName, axis=1, inplace=True)
            encoded_df.fillna(0, inplace=True)
            return dataset, encoded_df, LEncoder, OHEncoder, mode_value

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: categoryEncoder :: Error Occurred: {}".format(
                    e
                )
            )
            return None

    def categoryEncoderTest(
        self, dataset, colName, LEncoder, OHEncoder, imputer_value, unique_count=-1
    ):
        try:
            dataset[colName].fillna(imputer_value, inplace=True)

            # if dataset[colName].dtype.name not in ["category", "object"]:
            #     dataset[colName] = dataset[colName].astype("Int64")
            dataset[colName] = dataset[colName].astype(str)
            dataset[colName] = dataset[colName].map(
                lambda s: 0 if s not in LEncoder else LEncoder[s]
            )
            encoded_df = OHEncoder.transform(
                dataset[colName].values.ravel().reshape(-1, 1)
            )
            encoded_df = pd.DataFrame(encoded_df)

            if unique_count != -1:
                column = np.where(OHEncoder.categories_[0] == unique_count + 1)[0]
                if len(column):
                    encoded_df = encoded_df.drop(
                        columns=column[0],
                        axis=1,
                    )

            encoded_df.columns = [
                colName + "_" + str(i) for i in range(len(encoded_df.columns))
            ]

            dataset.drop(colName, axis=1, inplace=True)
            encoded_df.fillna(0, inplace=True)
            return dataset, encoded_df

        except Exception as e:
            self.LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: categoryEncoderTest :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    @staticmethod
    def processData(dataset, configID):
        LOGGER = logging.getLogger("Pipeline :: Train")

        try:
            pipelineProcess = Pipeline()
            columns = dataset.columns
            descriptionMap = {}

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processData :: Train Records count: {}, Train Fields count: {}, for ID: {}".format(
                    len(dataset), len(columns), configID
                )
            )

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processData :: TrainData PreProcess Started for ID: {}".format(
                    configID
                )
            )

            encoded_dfs = []
            to_encode_count = 0
            for colName in columns:
                if colName == Constants.USER_ID_COLUMN:
                    continue

                uniqueValues = len(pd.unique(dataset[colName].dropna()))
                dtype = dataset[colName].dtype.name

                if uniqueValues <= 1 or is_datetime(dataset[colName]):
                    continue

                if dtype not in ["category", "object"]:
                    value_ = dataset[colName].iloc[0]
                    for val in dataset[colName].unique():
                        if math.isnan(val) or val in ["None", "nan", np.nan]:
                            continue
                        value_ = int(val)
                        break

                    if len(str(value_).strip()) >= 9:
                        if uniqueValues <= Constants.UNIQUE_VALUES_COUNT:
                            to_encode_count += 1

                    elif uniqueValues <= Constants.UNIQUE_VALUES_COUNT:
                        to_encode_count += 1

                elif dtype in ["category", "object"]:
                    if uniqueValues <= Constants.UNIQUE_VALUES_COUNT:
                        to_encode_count += 1
                    # to_encode_count += 1

            optimized_unique_values_count = min(
                20,
                int(
                    (1000 - (len(columns) - 1 - to_encode_count))
                    / (to_encode_count + 1)
                ),
            )

            for colName in columns:
                if colName == Constants.USER_ID_COLUMN:
                    continue

                uniqueValues = len(pd.unique(dataset[colName].dropna()))
                dtype = dataset[colName].dtype.name

                if uniqueValues <= 1 or is_datetime(dataset[colName]):
                    dataset = dataset.drop(columns=colName, axis=1)

                    descriptionMap[colName] = ColumnDescription(
                        dataType=dtype, isValid=False, partitions=()
                    )

                elif dtype not in ["category", "object"]:
                    value_ = dataset[colName].iloc[0]
                    for val in dataset[colName].unique():
                        if math.isnan(val) or val in ["None", "nan", np.nan]:
                            continue
                        value_ = int(val)
                        break

                    if len(str(value_).strip()) >= 9:
                        if uniqueValues <= Constants.UNIQUE_VALUES_COUNT:
                            (
                                dataset,
                                encoded_df,
                                Lencoder,
                                Oencoder,
                                cat_imputer,
                            ) = pipelineProcess.categoryEncoder(
                                dataset=dataset,
                                colName=colName,
                                unique_value_count=optimized_unique_values_count,
                                under_unique=True,
                            )

                            encoded_dfs.append(encoded_df)

                            descriptionMap[colName] = ColumnDescription(
                                dataType="object",
                                isValid=True,
                                partitions=(
                                    None,
                                    (
                                        Lencoder,
                                        Oencoder,
                                        cat_imputer,
                                        optimized_unique_values_count,
                                    ),
                                ),
                            )
                        else:
                            dataset = dataset.drop(columns=colName, axis=1)

                            descriptionMap[colName] = ColumnDescription(
                                dataType=dtype, isValid=False, partitions=()
                            )

                    elif uniqueValues <= Constants.UNIQUE_VALUES_COUNT:
                        (
                            dataset,
                            encoded_df,
                            Lencoder,
                            Oencoder,
                            cat_imputer,
                        ) = pipelineProcess.categoryEncoder(
                            dataset=dataset,
                            colName=colName,
                            unique_value_count=optimized_unique_values_count,
                            under_unique=True,
                        )

                        encoded_dfs.append(encoded_df)

                        descriptionMap[colName] = ColumnDescription(
                            dataType="object",
                            isValid=True,
                            partitions=(
                                None,
                                (
                                    Lencoder,
                                    Oencoder,
                                    cat_imputer,
                                    optimized_unique_values_count,
                                ),
                            ),
                        )

                    else:
                        (
                            dataset,
                            _,
                            cut_bin,
                            num_imputer,
                        ) = pipelineProcess.numericBinning(dataset, colName)

                        dataset, scaler, range = pipelineProcess.scaler(
                            dataset,
                            colName,
                            type=Constants.SCALE_NUM_DATA,
                            scaler=None,
                            imputer_value=num_imputer,
                        )

                        descriptionMap[colName] = ColumnDescription(
                            dataType=dtype,
                            isValid=True,
                            partitions=(cut_bin, scaler, range, num_imputer),
                        )

                elif dtype in ["category", "object"]:
                    if uniqueValues > Constants.UNIQUE_VALUES_COUNT:
                        # encode cat columns with top unique values
                        # (
                        #     dataset,
                        #     encoded_df,
                        #     Lencoder,
                        #     Oencoder,
                        #     cat_imputer,
                        # ) = pipelineProcess.categoryEncoder(
                        #     dataset=dataset, colName=colName, unique_value_count=optimized_unique_values_count,
                        #     under_unique=True
                        # )
                        #
                        # encoded_dfs.append(encoded_df)
                        #
                        # descriptionMap[colName] = ColumnDescription(
                        #     dataType=dtype,
                        #     isValid=True,
                        #     partitions=(None, (Lencoder, Oencoder, cat_imputer, optimized_unique_values_count)),
                        # )

                        dataset = dataset.drop(columns=colName, axis=1)

                        descriptionMap[colName] = ColumnDescription(
                            dataType=dtype, isValid=False, partitions=()
                        )

                    else:
                        (
                            dataset,
                            encoded_df,
                            Lencoder,
                            Oencoder,
                            cat_imputer,
                        ) = pipelineProcess.categoryEncoder(
                            dataset=dataset,
                            colName=colName,
                            unique_value_count=optimized_unique_values_count,
                            under_unique=True,
                        )

                        encoded_dfs.append(encoded_df)

                        descriptionMap[colName] = ColumnDescription(
                            dataType=dtype,
                            isValid=True,
                            partitions=(
                                None,
                                (
                                    Lencoder,
                                    Oencoder,
                                    cat_imputer,
                                    optimized_unique_values_count,
                                ),
                            ),
                        )

                else:
                    dataset = dataset.drop(columns=colName, axis=1)

                    descriptionMap[colName] = ColumnDescription(
                        dataType=dtype, isValid=False, partitions=()
                    )

            if len(encoded_dfs):
                encoded_dfs = pd.concat(encoded_dfs, copy=False, axis=1)
                dataset = pd.concat((dataset, encoded_dfs), copy=False, axis=1)
                descriptionMap[Constants.MAX_DISTANCE_NAME] = (
                    Pipeline().getMaxDistance(
                        dataset.drop(Constants.USER_ID_COLUMN, axis=1).values
                    )[2]
                    ** 2
                )

                del encoded_dfs

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processData :: TrainData PreProcess Completed for ID: {}".format(
                    configID
                )
            )

            return dataset, descriptionMap

        except Exception as e:
            LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: processData :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

    @staticmethod
    def processTestData(dataset, descriptionMap, configID):
        LOGGER = logging.getLogger("Pipeline :: Test")
        try:
            pipelineProcess = Pipeline()
            columns = set(dataset.columns)

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processTestData :: Test Records count: {}, Test Fields count: {}, for ID: {}".format(
                    len(dataset), len(columns), configID
                )
            )

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processTestData :: TestData PreProcess Started for ID: {}".format(
                    configID
                )
            )

            encoded_dfs = []

            for colName in descriptionMap.keys():
                if (
                    colName == Constants.USER_ID_COLUMN
                    or colName == Constants.MAX_DISTANCE_NAME
                ):
                    continue

                if colName not in columns:
                    # raise Exception(
                    #     "Test Data Columns does not match with the Trained Data Columns"
                    # )
                    LOGGER.info(
                        "similarity :: modelUtils :: Pipeline :: processTestData :: Data Columns does not match with the Trained Data Columns (Column: {} maybe deleted): {}".format(
                            colName, configID
                        )
                    )
                    return {
                        "status": "error",
                        "code": "INPUT_DATA_ERROR",
                        "message": "Data Columns does not match with the Trained Data Columns (Column: {} maybe deleted)".format(
                            colName
                        ),
                    }

                if not descriptionMap[colName].getIsValid():
                    dataset.drop(colName, axis=1, inplace=True)
                    continue

                dtype = descriptionMap[colName].getDataType()
                if dtype not in ["category", "object"]:
                    dataset, _, _ = pipelineProcess.scaler(
                        dataset,
                        colName,
                        type=Constants.SCALE_NUM_DATA,
                        scaler=descriptionMap[colName].getPartitions()[1],
                        range=descriptionMap[colName].getPartitions()[2],
                        imputer_value=descriptionMap[colName].getPartitions()[3],
                    )

                elif dtype in ["category", "object"]:
                    if len(descriptionMap[colName].getPartitions()[1]) == 4:
                        dataset, encoded_df = pipelineProcess.categoryEncoderTest(
                            dataset,
                            colName,
                            descriptionMap[colName].getPartitions()[1][0],
                            descriptionMap[colName].getPartitions()[1][1],
                            descriptionMap[colName].getPartitions()[1][2],
                            descriptionMap[colName].getPartitions()[1][3],
                        )
                    else:
                        dataset, encoded_df = pipelineProcess.categoryEncoderTest(
                            dataset,
                            colName,
                            descriptionMap[colName].getPartitions()[1][0],
                            descriptionMap[colName].getPartitions()[1][1],
                            descriptionMap[colName].getPartitions()[1][2],
                        )

                    encoded_dfs.append(encoded_df)

            if len(encoded_dfs):
                encoded_dfs = pd.concat(encoded_dfs, copy=False, axis=1)
                dataset = pd.concat((dataset, encoded_dfs), copy=False, axis=1)
                del encoded_dfs

            LOGGER.info(
                "similarity :: modelUtils :: Pipeline :: processTestData :: TestData PreProcess Completed for ID: {}".format(
                    configID
                )
            )

            return dataset

        except Exception as e:
            LOGGER.exception(
                "similarity :: modelUtils :: Pipeline :: processTestData :: Error Occurred: {}".format(
                    e
                ),
            )
            return None

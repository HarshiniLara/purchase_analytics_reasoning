import pandas as pd


class Model:
    model = None
    __algorithm = None
    __idRowMap = None
    __uniqueColumn = None
    __descriptionMap = None
    __columns = None
    __preprocessed = False

    def __init__(
        self,
        model,
        algorithm=None,
        uniqueColumn=None,
        dataFrame=None,
        descriptionMap=None,
        preprocessed=False,
        instantServing=False,
    ):
        self.model = model
        self.__algorithm = algorithm
        if instantServing:
            self.__uniqueColumn = uniqueColumn
            self.__descriptionMap = descriptionMap
            self.__columns = dataFrame.drop(uniqueColumn, axis=1).columns
            self.__preprocessed = preprocessed
        elif uniqueColumn is not None and dataFrame is not None:
            self.__idRowMap = {}
            self.__uniqueColumn = uniqueColumn
            self.__descriptionMap = descriptionMap
            self.__columns = dataFrame.drop(uniqueColumn, axis=1).columns
            self.__addData(uniqueColumn, dataFrame)
            self.__preprocessed = preprocessed

    def __addData(self, uniqueColumn, dataFrame):
        idValues = dataFrame[uniqueColumn].values
        features = dataFrame.drop(uniqueColumn, axis=1).values
        self.__idRowMap.update({id: val for id, val in zip(idValues, features)})
        # Note: if ID values are duplicates, it will replace

    def updateData(self, uniqueColumn, dataFrame):
        self.__addData(uniqueColumn, dataFrame)

    def getModel(self):
        return self.model

    def getAlgorithm(self):
        return self.__algorithm

    def getColumns(self):
        return self.__columns

    def getUniqueColumn(self):
        return self.__uniqueColumn

    def isDataStored(self):
        return self.__idRowMap is not None

    def isDataPreprocessed(self):
        return self.__preprocessed

    def getDataFrame(self, ids=None):
        values = []
        df = pd.DataFrame

        if ids is None:
            for val in self.__idRowMap.values():
                values.append(val)
            df = pd.DataFrame(values, columns=self.__columns)
            df[self.__uniqueColumn] = self.__idRowMap.keys()

        else:
            for id in ids:
                values.append(self.__idRowMap[id])
            df = pd.DataFrame(values, columns=self.__columns)
            df[self.__uniqueColumn] = ids

        return df

    def getDescriptionMap(self):
        return self.__descriptionMap

from src.PurchaseAnalytics.similarity.v1_1.dataUtils.similarityInputDataset import (
    SimilarityInputDataset,
)


class SimilarityInput:
    __configId = None
    __dataset = None
    __descriptionMap = {}

    def __init__(self):
        super()

    def setDescriptionMap(self, descriptionMap):
        self.__descriptionMap = descriptionMap

    def setConfigId(self, configId):
        self.__configId = configId

    def setDataset(self, dataFrame, uniqueColumn):
        self.__dataset = SimilarityInputDataset()
        if dataFrame is None:  # check pd instance or empty df
            raise ValueError("Dataframe is None")
        self.__dataset.setDataFrame(dataFrame=dataFrame.copy())
        if uniqueColumn is None:
            raise ValueError("UniqueColumn is None")
        self.__dataset.setUniqueColumn(uniqueColumn=uniqueColumn)

    def getDescriptionMap(self):
        return self.__descriptionMap

    def getConfigId(self):
        return self.__configId

    def getDataset(self):
        return self.__dataset

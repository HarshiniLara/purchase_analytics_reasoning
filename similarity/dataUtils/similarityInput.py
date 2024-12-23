from src.PurchaseAnalytics.similarity.dataUtils.similarityInputDataset import (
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
        self.__dataset.setDataFrame(dataFrame=dataFrame.copy())
        self.__dataset.setUniqueColumn(uniqueColumn=uniqueColumn)

    def getDescriptionMap(self):
        return self.__descriptionMap

    def getConfigId(self):
        return self.__configId

    def getDataset(self):
        return self.__dataset

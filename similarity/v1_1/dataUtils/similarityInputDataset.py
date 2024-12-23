from src.PurchaseAnalytics.similarity.v1_1.dataUtils.config import Constants


class SimilarityInputDataset:
    __dataFrame = None
    __uniqueColumn = None

    def __init__(self):
        super()

    def setUniqueColumn(self, uniqueColumn):
        self.__uniqueColumn = uniqueColumn
        Constants.USER_ID_COLUMN = uniqueColumn

    def setDataFrame(self, dataFrame):
        self.__dataFrame = dataFrame

    def getUniqueColumn(self):
        return self.__uniqueColumn

    def getDataFrame(self):
        return self.__dataFrame

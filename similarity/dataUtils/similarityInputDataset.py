from src.PurchaseAnalytics.similarity.dataUtils.config import Constants


class SimilarityInputDataset:
    __dataFrame = None
    __uniqueColumn = None

    def __init__(self):
        super()

    def setUniqueColumn(self, uniqueColumn):
        self.__dataFrame = self.__dataFrame.rename(
            columns={uniqueColumn: Constants.USER_ID_COLUMN}
        )
        self.__uniqueColumn = Constants.USER_ID_COLUMN

    def setDataFrame(self, dataFrame):
        self.__dataFrame = dataFrame

    def getUniqueColumn(self):
        return self.__uniqueColumn

    def getDataFrame(self):
        return self.__dataFrame

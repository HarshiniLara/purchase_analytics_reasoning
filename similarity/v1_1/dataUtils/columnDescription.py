class ColumnDescription:
    __dataType = None
    __isValid = True
    __partitions = None

    def __init__(self, dataType, isValid, partitions) -> None:
        self.__dataType = dataType
        self.__isValid = isValid
        self.__partitions = partitions

    def __str__(self):
        return "{0} {1} {2}".format(self.__dataType, self.__isValid, self.__partitions)

    def getDataType(self):
        return self.__dataType

    def getIsValid(self):
        return self.__isValid

    def getPartitions(self):
        return self.__partitions

import logging

logging.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=logging.DEBUG,
)


class Logger:
    __LOGGER = None

    def __init__(self, name):
        super()
        self.__LOGGER = logging.getLogger(name)

    def getLogger(self):
        return self.__LOGGER

    def getLoggerCritical(
        self,
    ):
        return logging.CRITICAL

    def info(self, name):
        self.__LOGGER.info(name)

    def log(self, mode, value):
        self.__LOGGER.log(mode, value)

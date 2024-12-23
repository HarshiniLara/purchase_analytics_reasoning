import numpy as np


class Constants:
    USER_ID_COLUMN = "customerID"  # Do Not Change
    UNIQUE_VALUES_COUNT = 50
    NEAREST_NEIGHBOURS = 10
    NUMERIC_BIN_SIZE = 10
    MAX_LIMIT_MODEL = 600000
    DISTANCE_METRIC = "l2"
    MIN_MAX_RANGE = (0, 1)
    PERCENTILE_VALUES = (2, 9)
    SCALE_NUM_DATA = "minmax"

    MAX_DISTANCE_NAME = "overall_maxdist"
    NULL_CHECK = ("None", "none", "nan", "Nan", "NaN", "<NA>", np.nan, float("nan"))

"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   19/12/23

"""
from enum import Enum

# [General Constants ]
REAS_USER_ID_COLUMN = 'reas_user_id'
REAS_PRODUCT_ID_COLUMN = 'reas_product_id'
REAS_TRANSACTION_ID_COLUMN = 'transaction_id'
REAS_TRANSACTION_DATE_COLUMN = 'reas_time_stamp'
REAS_RECOMMENDED_PRODUCT_LIST = 'reas_recommended_products'
REAS_INTERACTION_COLUMN = 'reas_interaction'
NUM_RECOMMENDATION = 2
REAS_PURCHASE_PROBABILITY = "purchase_probability"
USER_COLUMN_COUNT = 10

# [reference customer constants]
REFERENCE_CUSTOMER_KEY = "reference_customers"
MATCHING_ATTRIBUTES_KEY = "matching_attributes"
MATCHING_SCORES_KEY = "matching_scores"

# [Data Info Constants ]
USER_COLUM = 'user'
PRODUCT_COLUMN = 'item'
LABEL_COLUMN = 'label'
LABEL_VALUE = 1
TRANSACTION_DATE_COLUMN = 'time'

# [DIN]
DIN_TASK = 'ranking'
DIN_LOSS_TYPE = {'cross_entropy', 'focal'}
DIN_EMBED_SIZE = 16
DIN_N_EPOCHS = 10
DIN_LEARNING_RATE = 0.001
DIN_LEARNING_RATE_DECAY = False
DIN_REGULARIZATION = None
DIN_BATCH_SIZE = 64
DIN_SAMPLER = {'random', 'unconsumed', 'popular'}
DIN_NUMBER_OF_NEGATIVE_SAMPLES_TO_BE_CONSIDER = 1
DIN_USE_OF_BATCH_NORMALIZATION = True
DIN_HIDDEN_UNITS = (110, 32)
DIN_NO_OF_RECENT_BEHAVIOUR_TO_BE_NOTED = 10
DIN_USE_OF_TENSOR_FLOW_ATTENTION_FOR_FAST = True
DIN_RECOMMENDATION_COUNT = 3
DIN_VISITED = 0
DIN_INSTALLED = 1
DIN_CALLED_FOR_VISITED = 0
DIN_CALLED_FOR_INSTALLED = 1

# [Subseq Constants ]
SUBSEQ_THRESHOLD_PARAM = 2
SUBSEQ_RECOMMENDATION_COUNT = 2

# [evaluation Constants]
REAS_PREDICTED_PRODUCT_ID_COLUMN = 'reas_predicted_product_id'
RECOMMENDATION_TYPE = "type"
LEVEL_1 = "level_1"
LEFT_JOIN = "left"
SCORE_INFO = "score_info"
PRECISION = "precision"
RECALL = "recall"
COVERAGE = "coverage"
NDCG = "ndcg"
ACCURACY = "accuracy"
MODEL = "model"
MODELS = "models"
PREDICTION_INPUT_SEQUENCE = "prediction_input_sequence"
PREDICTION_INPUT = "prediction_input"
REFERENCE_CUSTOMER = "reference_customer"
STATS = "stats"
MODEL_OBJECT = "model_object"
MODEL_NAME = "model_name"
MODEL_SCORE = "model_score"
MATCH = "Match"

# [Time Constants]
TIMEOUT = 1200

# [Pixie Constants]
NUMBER_OF_RECOMMENDATIONS_TO_BE_RETURNED = 5
DEPTH = 10
N_EPOCHS = 10000
HIGHER_WEIGHT = 1.0
LOWER_WEIGHT = 0.01
BULK_PREDICT = False
SIMILARITY_THRESHOLD = 0.2
USE_ENCODING = False
CONSUMED_PRODUCTS_TO_BE_SHOWN = False
DEFAULT_WEIGHT_LAST_BUY_ID = 0.99
PRODUCT_FEATURES_COLUMN = "product_features"
USER_FEATURES_COLUMN = "user_features"
TIME_DIFFERENCE_COLUMN = "time_difference"
USER_NODE_TYPE = "user"  # check with Hamsaa
PRODUCT_NODE_TYPE = "product"  # check with Hamsaa
GROUP = "group"  # check with Hamsaa

# [TrendAnalyzer Constants]
TIMESTAMP_COLUMN = 'reas_timestamp'
CONFIDENCE_SCORE = 60
PRODUCT_ID_COLUMN_COUNT = "reas_product_id_count"
PRODUCT_ID_COLUMN_COUNT_LIST = "reas_product_id_count_list"
Z_SCORE = "z_score"
INDEX = "index"
MILLISECONDS = "ms"
ONE_DAY_FREQUENCY = "1D"
PURCHASE_COUNTS = "Purchase_Count"

# [Reasoning Insights]
USER_SCORE_BASED_ON_TRANSACTION = 'user_score_based_on_transaction'
PRODUCT_SCORE_BASED_ON_TRANSACTION = 'product_score_based_on_transaction'
PRODUCT_CHOICE_SCORE = 'product_choice_score'
TRENDING_SCORE_OF_THE_PRODUCT = 'trending_score_of_the_product'
IGNORING_IMPACT_SCORE = 'ignoring_impact_score'
METRICS = 'metrics'
REAS_PRODUCT_ID_COLUMN_LIST = 'reas_product_ids'
TRENDING_PERCENTAGE = 'Trending_Percentage'

# [DATASET INFO]
USER_COUNT = 'user_count'
PRODUCT_COUNT = 'product_count'
TRANSACTION_COUNT = 'transaction_count'
PURCHASING_USERS_COUNT = 'purchasing_users_count'
SINGLE_PURCHASE_USERS_COUNT = 'single_purchase_users_count'
MULTI_PURCHASE_USERS_COUNT = 'multi_purchase_users_count'
USER_DF_NUM_COLUMNS = 'user_df_num_cols'
PRODUCT_DF_NUM_COLUMNS = 'product_df_num_cols'
TRANSACTION_DF_NUM_COLUMNS = 'transaction_df_num_cols'
REAS_ID = 'recommendation_id'
ZG_ID = "organization_id"

# [Predictor]
PREDICTIONS = "predictions"
SPLITTED_INPUT = "splitted_input"
PROCESSED_INPUT = "processed_input"
MULTI_MODEL_INFO = "multi_model_info"
CATEGORY_RUN_TIME = "total_category_run_time"
MODEL_OBJECT_SIZE = "model_object_size_in_KB"
DATASET_INFO = "dataset_info"

# [splitter]
SPLIT_INFO = "split_info"
TRAIN_SPLIT = "train_split"
USER_SPLIT = "user_split"
TRANSACTION_SPLIT = "transaction_split"
PRODUCT_SPLIT = "product_split"
TEST_SPLIT = "test_split"

# [Light Repeat]
COUNT = "count"
CO_EFFICIENT_OF_VARIATION_THRESHOLD = 0.2
NEXT_BUY_TIME = "nextBuyTime"
EVENT_ID = "Event_Id"
DATE_TEST = "Date_test"
DATE_PREDICTED = "Date_predicted"
DATE_DIFFERENCE = "Date_Difference"
SQUARED_DATE_DIFFERENCE = "Squared_Date_Difference"
MILLIE_SECONDS = "ms"
RECURRENCE_RATE = "Recurrence_rate"
MAE = "Mean_Absolute_Error"
MSE = "Mean_Squared_Error"
EVENT_COLUMN = "event_column"
REBUY_STATIC_KEY_FORMAT = "main-text"
REBUY_NUMBER_KEY = "#number"
REBUY_STATIC_KEY = "staticKey"
REBUY_DYNAMIC_KEY = "dynamicKey"
REBUY_HOW_LONG_COLUMN = "howLong"




# [Purchase Probability]
USER_WEIGHT = 0.3
PRODUCT_WEIGHT = 0.25
PRODUCT_CHOICE_WEIGHT = 0.275
TRENDING_WEIGHT = 0.175


# [status]
class Status(Enum):
    FAILURE = 'FAILURE'
    SUCCESS = 'SUCCESS'
    ERROR = 'ERROR'


class Recommendation_Feature(Enum):
    FIRST_BUY = "first_buy"
    NEXT_BUY = "next_buy"
    CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT = "customer_who_bought_also_bought"
    FREQUENT_BUY = "frequent_buy"
    RE_BUY = "recurrence_finder"
    REFERENCE_CUSTOMER = "reference_customer"
    REASONING_MODEL = "reasoning_model"
    NEXT_PURCHASE_DATE = "next_purchase_date"
    SUMMARY = "summary"

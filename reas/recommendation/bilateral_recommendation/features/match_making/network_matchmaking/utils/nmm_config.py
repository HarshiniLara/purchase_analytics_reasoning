from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_config import \
    DPKGNN_CONFIG

class NMM_CONFIG(DPKGNN_CONFIG):
    """
        Feature config - Config on top of DPKGNN Model
    """
    MIN_TRIPLETS_TO_RETRAIN = 1000                # [production: 1000       testing: 1]
    MIN_TRIPLETS_TO_RETRAIN_INTERACTIONS = 50   # [production: 50        testing: 1]
    MIN_TRIPLETS_TO_RETRAIN_PREFERENCES = 20    # [production: 20         testing: 1]
    TOP_K = 10
    MAX_BULK_TOP_K = 25
    BULK_PREPROCESS_THRESHOLD = 50              # [production: 50        testing: 20]
    CAT_A_THRESH = 0.80
    CAT_B_THRESH = 0.70

    # PAST_EVENTS_THRESHOLD = 60 * 60 * 24 * 3  # production: 60*60*24*3 - 3 days # test: 60*60 - 1 minute
    LIVE_EVENT_EXPIRY = 1 * 60 * 60  # 1 hour. # production: 1 hour # test: 1 minute

    NEW_ATTENDEES_TIME_THRESHOLD = 24 * 60 * 60  # 24 hours.
    NEW_ATTENDEES_COUNT_THRESHOLD = 1000     # production: 100 # test: 5

    NEW_ATTENDEES_TIME_THRESHOLD_LIVE = 5 * 60  # 5 minutes.
    NEW_ATTENDEES_COUNT_THRESHOLD_LIVE = 20  # production: 20 # test: 5

    ZOS_TEMPORARY_OBJECT_EXPIRY_THRESHOLD = 60 * 60 * 24 * 30   # 30 days
    TRAINING_STATUS_EXPIRY_THRESHOLD = 60 * 60  # 1 hour


    def __init__(self):
        super().__init__()

    @staticmethod
    def set_batch_size(n_triplets):
        if n_triplets < 100:
            return 8
        elif n_triplets < 1000:
            return 32
        elif n_triplets < 5000:
            return 64
        elif n_triplets < 10000:
            return 256
        elif n_triplets < 20000:
            return 512
        else:
            return 2096


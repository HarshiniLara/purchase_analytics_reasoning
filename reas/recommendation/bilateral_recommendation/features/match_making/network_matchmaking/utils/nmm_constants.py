from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
        import Training_Mode, Triplet_Labels


class Network_Matchmaking_Constants:

    # Model specific
    Training_Mode = Training_Mode
    LABEL = Triplet_Labels

    # ZOS Meta
    BUCKET_NAME = "crmintelligence-bs-network-matchmake"   # CSEZ : common-bucket , LZ : crmintelligence-bs-network-matchmake
    KEY_SCHEMA = "ZGID_IDFR"

    # PyCache
    PYCACHE_SEGMENT = "network_matchmaking"

    # ZOS Object Identifiers
    ZOS_ATOMIC_FILES = "atomic_files"
    ZOS_MODELS = "models"
    ZOS_DATA_LOADER = "data_loader"
    ZOS_EVENT_CATALOG = "event_catalog_EVENTID"
    ZOS_EVENT_MATCHMAKING = "event_matchmaking_EVENTID"
    ZOS_DATA_SAMPLER = "data_sampler"
    ZOS_NEW_ATTENDEES = "new_attendees"
    ZOS_LIVE_EVENTS = "live_events"
    ZOS_NEW_ATTENDEES_CONSUMER = "new_attendees_consumer"
    ZOS_TRAINED_USERS = "trained_users"
    ZOS_TRAINED_TRIPLET_COUNTS = 'trained_triplet_counts'

    # REDIS Object Identifiers
    REDIS_LIVE_EVENT = 'live_event'
    REDIS_TRAINING_STATUS = 'training_status'
    REDIS_PREFERENCE_ADDITION_COUNT = 'attendee_preference_addition_count'
    REDIS_PREFERENCE_DELETION_COUNT = 'attendee_preference_deletion_count'

    # Rabbit MQueue
    BULK_TRAINING_QUEUE = "network_matchmaking_training_queue"  # CSEZ : network_matchmaking_training_queue_test , >LZ :  network_matchmaking_training_queue
    RETRAINING_QUEUE = "network_matchmaking_retraining_queue"  # CSEZ : network_matchmaking_retraining_queue_test , >LZ : network_matchmaking_retraining_queue

    # Pretrained Models
    class Text_Models:
        MINILM_MODEL = "all-MiniLM-L6-v2"
        PARAPHRASE_MODEL = "paraphrase-multilingual-MiniLM-L12"


    #Local Testing
    # SAVE_LOCALLY = True
    SAVE_LOCALLY = False
    LOCAL_PATH = '../pickles/'
    # LOCAL_PATH = '/Users/graison-15153/CSEZ_Setup/Network_MatchMaking/pickles/'


    # Column names
    class UPROF_COLS:
        ID = 'id'
        ID_Active = 'id_a'
        ID_Passive = 'id_p'
        ID_Lookup_Active = 'lookup_id_a'
        ID_Lookup_Passive = 'lookup_id_p'
        ID_Remap_Active = 'remap_id_a'
        ID_Remap_Passive = 'remap_id_p'

        EVENTS = 'event_ids'

        INTERACTIONS = 'interactions'
        MATCHED_INTERACTIONS = 'matched_interactions'
        PREF_COL = "EXP_PREFERENCES_COL"

        IS_TRAINED = 'is_trained'
        IS_INTERACTIONS_TRAINED = 'is_interactions_trained'

        EMBEDDING = 'user_embedding'

        default_user_profile_columns = [
                ID, ID_Active, ID_Passive, ID_Lookup_Active, ID_Lookup_Passive, ID_Remap_Active, ID_Remap_Passive,
                EVENTS,
                PREF_COL, INTERACTIONS , MATCHED_INTERACTIONS,
                IS_TRAINED, IS_INTERACTIONS_TRAINED,
                EMBEDDING
        ]

    # User Pre-embeddings:
    # pass

    # Columns supported
    BLACKLISTED_COLS = [
        "name", "first name", "last name", "phone", "phone number",
        "email", "email id", "age"
    ]

    WHITELISTED_COLS = [
        "company name", "company", "designation", "interests", "skills"
    ]





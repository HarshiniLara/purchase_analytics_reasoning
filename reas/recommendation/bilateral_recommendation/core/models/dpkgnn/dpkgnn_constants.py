

class Triplet_Labels:
    Entity_to_Entity = 'E-E'
    User_to_Entity = 'U-E'
    Preference = 'PREF'
    CF_Train = 'CF_TRAIN'
    CF_Test = 'CF_TEST'
    INTERACTION = 'U-U_Interaction'
    MATCH = 'U-U_Matched_Interaction'

class Training_Mode:
    KG = 'KG'
    USER_KG = 'USER-KG'
    CF = 'USER-CF'
    PREF = 'USER-PREF'
    ATTN = 'UPDATE_ATTENTION'
    PRED = 'PREDICT'


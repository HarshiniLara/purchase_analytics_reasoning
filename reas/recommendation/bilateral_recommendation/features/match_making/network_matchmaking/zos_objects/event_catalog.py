import pandas as pd

from .nmm_zos_object import ZOS_Object
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST

class Event_Catalog(ZOS_Object):
    key_idfr = CONST.ZOS_EVENT_CATALOG
    py_cache_sync = False
    is_temporary = True
    def __init__(self, zgid, event_id):
        super().__init__(zgid)
        self.key_idfr = Event_Catalog.__mod_key_idfr(event_id)
        self.event_id = event_id
        self.key = self.make_key(zgid, event_id)
        self.users_catalog: pd.DataFrame = pd.DataFrame()    # user_id, lookup_id_a, lookup_id_p, is_trained, has_new_interactions
        # And others that are related to the event and are useful for prediction and finetuning

    @staticmethod
    def __mod_key_idfr(event_id):
        return Event_Catalog.key_idfr.replace("EVENTID", event_id)

    @staticmethod
    def make_key(zgid, event_id):
        return CONST.KEY_SCHEMA.replace("ZGID", zgid).replace("IDFR", Event_Catalog.__mod_key_idfr(event_id))


    @staticmethod
    def load(cls, zgid, event_id=None, key_name=None):
        if key_name:
            return ZOS_Object.load(Event_Catalog, zgid, key_name=key_name)
        else:
            return ZOS_Object.load(Event_Catalog, zgid, key_name=Event_Catalog.make_key(zgid, event_id))

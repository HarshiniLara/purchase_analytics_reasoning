import json
import logging

import pandas as pd

from .nmm_zos_object import ZOS_Object
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST

USERS = "IDs"
RECOMMENDATION = "recommendations"

class Event_Network_Matchmaking(ZOS_Object):
    key_idfr = CONST.ZOS_EVENT_MATCHMAKING
    py_cache_sync = True
    is_temporary = True
    def __init__(self, zgid, event_id):
        super().__init__(zgid)
        self.key_idfr = Event_Network_Matchmaking.__mod_key_idfr(event_id)
        self.event_id = event_id
        self.key = self.make_key(zgid, event_id)
        """
            key, combined, attendees_like_him, attendees_with_similar_taste,
            attendees_similar_to_matched_interactions, attendees_similar_to_interactions, 
            
            attendees_similar_to_favorite_attendee, 
            
            filtered_attendees, other_similar_filtered_attendees
        """
        self.__data: dict = {
            USERS: [],
            RECOMMENDATION: {}
        }

    @staticmethod
    def __mod_key_idfr(event_id):
        return Event_Network_Matchmaking.key_idfr.replace("EVENTID", event_id)

    @staticmethod
    def make_key(zgid, event_id):
        return CONST.KEY_SCHEMA.replace("ZGID", zgid).replace("IDFR", Event_Network_Matchmaking.__mod_key_idfr(event_id))


    @staticmethod
    def load(cls, zgid, event_id=None, key_name=None):
        if key_name:
            return ZOS_Object.load(Event_Network_Matchmaking, zgid, key_name=key_name)
        else:
            return ZOS_Object.load(Event_Network_Matchmaking, zgid, key_name=Event_Network_Matchmaking.make_key(zgid, event_id))

    def __encode(self, _id, create_new=True):
        # ID to Index
        try:
            idx = self.__data[USERS].index(_id)
        except ValueError:
            if create_new:
                idx = len(self.__data[USERS])
                self.__data[USERS].append(_id)
            else:
                idx = None
        return idx

    def __decode(self, idx):
        # Index to ID
        return self.__data[USERS][idx]


    def set(self, attendee_id, recommendations: dict):
        attendee_idx = self.__encode(attendee_id)
        self.__data[RECOMMENDATION][attendee_idx] = {
            section: [
                {
                    'attendee_id': self.__encode(recommended_one['attendee_id']),
                    'score': recommended_one['score']
                }
                for recommended_one in recommendations[section]
            ]
            for section in recommendations
        }

    def get(self, attendee_id, default=None, enable_logging=True):
        if enable_logging:
            logging.info(f"\n\n\n\n########  NMM ZOS_Object  :    Getting recommendation for : {attendee_id} from saved results.")
        recommendations = default
        TOP_N = 0
        try:
            attendee_idx = self.__encode(attendee_id, create_new=False)
            if attendee_idx is not None:
                if enable_logging:
                    logging.info(f"\n\n\n\nAttendee index : {attendee_idx} \n\n\t recommendations: {self.__data[RECOMMENDATION][attendee_idx]}\n\n\n")
                recommendations = self.__data[RECOMMENDATION].get(attendee_idx, default)
                if recommendations != default:
                    recommendations = {
                        section: [
                            {
                                'attendee_id': self.__decode(recommended_one['attendee_id']),
                                'score': recommended_one['score']
                            }
                            for recommended_one in recommendations[section]]
                        for section in recommendations
                    }
                    TOP_N = max([len(recommendations[section]) for section in recommendations])
        except:
            logging.info("NMM ZOS_Object:   Exception while getting recommendation from saved results")
        return recommendations, TOP_N
        # return self.__data.get(key, default)

    def save(self):
        super(Event_Network_Matchmaking, self).save()
        try:
            pass
            # from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
            # from resources.handlers.zos.zosmanager import ZosManager
            # bucket_name = CONST.BUCKET_NAME
            # key = "{}_JSON".format(self.key)
            # data_json = json.dumps(self.__data)
            # logging.info(f"\n\n\n\n\nSaving ZOS Object JSON Key : {key} \t Bucket: {bucket_name}\n\n\n\n\n")
            # status = ZosManager.put_object(bucket_name=bucket_name, key_name=key, data_obj=data_json, overwrite=True)
            # if not status:
            #     raise Exception(f"Failed to write JSON object in ZOS.  Status : {status}")
        except:
            logging.info("Exception in saving Event_Network_Matchmaking JSON to ZOS!!!")


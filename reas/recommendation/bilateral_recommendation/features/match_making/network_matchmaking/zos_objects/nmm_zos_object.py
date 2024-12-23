import logging
import os
import pickle

from resources.handlers.zos.zosmanager import ZosManager
from resources.handlers.cache.crm_intellingencepy_cache_util import CrmIntelligencePyCacheUtil

from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from ..utils.nmm_config import NMM_CONFIG as CONF


class ZOS_Object:
    type = None
    key_idfr = ""
    py_cache_sync = True
    key_name = ""
    is_temporary = False

    def __init__(self, zgid):
        self.zgid = zgid
        self.key = self.make_key(zgid, self.key_idfr)

    def save(self):
        bucket_name = CONST.BUCKET_NAME
        key = ZOS_Object.make_key(self.zgid, self.key_idfr)

        logging.info(f"\n\n\n\n\nSaving ZOS Object Key : {key} \t Bucket: {bucket_name}\n\n\n\n\n")
        ttl = CONF.ZOS_TEMPORARY_OBJECT_EXPIRY_THRESHOLD if self.is_temporary else 0
        status = ZosManager.put_object(bucket_name=bucket_name, key_name=key, data_obj=self, overwrite=True, ttl=ttl)

        if not status:
            raise Exception(f"Failed to write object in ZOS.  Status : {status}")

        # If Local save
        if CONST.SAVE_LOCALLY:
            object_name = str(self.__class__.__name__) + "_" + key
            filepath = os.path.join(CONST.LOCAL_PATH, f"{object_name}.pkl")
            with open(filepath, 'wb') as file:
                pickle.dump(self, file)
                if self.__class__.__name__ == "Atomic_Files":
                    filepath = os.path.join(CONST.LOCAL_PATH, f"{object_name}-user_profiles.pkl")
                    with open(filepath, 'wb') as file1:
                        pickle.dump(self.user_profiles, file1)
                    filepath = os.path.join(CONST.LOCAL_PATH, f"{object_name}-entity_table.pkl")
                    with open(filepath, 'wb') as file2:
                        pickle.dump(self.entity_table, file2)

    @staticmethod
    def load(cls, zgid, key_idfr=None, key_name=None):
        if key_name is None:
            key_idfr = key_idfr if key_idfr is not None else cls.key_idfr
            key_name = ZOS_Object.make_key(zgid, key_idfr)

        objct = None
        try:
            bucket_name = CONST.BUCKET_NAME
            logging.info(f"\n\nKeyname : {key_name}")
            objct = ZosManager.get_object(bucket_name=bucket_name, key_name=key_name)

            # if CONST.SAVE_LOCALLY:
            #     object_name = str(cls.__name__) + "_" + key_name
            #     filepath = os.path.join(CONST.LOCAL_PATH, f"{object_name}.pkl")
            #     if os.path.exists(filepath):
            #         with open(filepath, 'rb') as file:
            #             objct = pickle.load(file)
        finally:
            return objct

    @staticmethod
    def make_key(zgid, idfr):
        return CONST.KEY_SCHEMA.replace("ZGID", zgid).replace("IDFR", idfr)

    def set_force_load(self, pycache_segment_name):
        if self.py_cache_sync:
            key = self.key
            CrmIntelligencePyCacheUtil.set_force_load_from_zos(segment_name=pycache_segment_name,
                                                               bucket_name=CONST.BUCKET_NAME, key_name=key)

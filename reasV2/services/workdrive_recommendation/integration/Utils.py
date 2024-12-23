import logging
import pandas as pd
from resources.utils.app_constants import AppProps
from resources.handlers.zos.zosmanager import ZosManager
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration import constants
import datetime
import numpy as np
from resources.utils.request_utils import RequestUtil


class Utils:

    @staticmethod
    def construct_response(status, code, message=" ", response=[]):
        return {
            "status": status,
            "code": code,
            "message": message,
            "response": response
        }

    @staticmethod
    def get_data_from_zos(config_id, key, is_pickle=False):
        try:
            key_name = str(config_id) + key
            logging.info(f"\n\n The key is \n\n {key_name}\n\n")
            response = ZosManager.get_object(constants.BUCKET_NAME, key_name, is_pickle_needed=is_pickle)
            return response
        except Exception as e:
            logging.exception(f"REAS :: Workdrive :: Exception occurred while getting from Zos :: {e}")

    @staticmethod
    def process_repeat_input(repeat_df):
        try:
            logging.info(f"REAS :: Workdrive :: Utils :: final processing of repeat result :: <initiated>")
            repeat_df = repeat_df.replace(0, np.nan)
            current_hour = datetime.datetime.now().hour
            repeat_df = repeat_df[['file_id', str(current_hour)]]
            filtered_df = repeat_df.dropna()
            repeat_file_list = filtered_df['file_id'][:10].to_list()
            logging.info(f"REAS :: Workdrive :: Utils :: final processing of repeat result :: <completed>")
            return repeat_file_list
        except Exception as e:
            logging.info(f"REAS :: Workdrive :: Utils :: Exception while process repeat input ::{e}")

    @staticmethod
    def get_ranked_list(personal_trending_list, community_trending_list, repeat_list):
        try:
            ranked_list = personal_trending_list[:10] + community_trending_list[:10] + list(repeat_list[:10])
            result = []
            outputList = []
            for elem in ranked_list:
                if isinstance(elem, list):
                    outputList.extend(elem)
                else:
                    outputList.append(elem)
            for element in outputList:
                if len(result) == 10:
                    break
                if element not in result:
                    result.append(element)
            return result
        except Exception as e:
            logging.exception("Exception occurred while ranking ", e)

    @staticmethod
    def callback_to_CrmIntelligence(key):
        try:
            className = constants.CLASS_PATH
            zos_key = key
            intelligence_URL = AppProps.APP_PROPS.get("API", "crmintelligence_url")
            URL = f"{intelligence_URL}/NotifyService?className={className}&zosPath={zos_key}"
            logging.info(f"call back url to Intelligence made successfully")
            if RequestUtil.do_http_request('POST', URL):
                logging.info(f"REAS :: communityConsumer :: callback Successful")
            else:
                logging.info(f"REAS :: communityConsumer :: callback failed")
        except Exception as e:
            logging.exception(f"REAS :: Exception occurred  while callback :: {e}")

    @staticmethod
    def save_data_in_Zos(config_id, data, key, is_pickle=True, bucket_name=constants.BUCKET_NAME):
        key_name = str(config_id) + key
        try:
            logging.info(f"REAS :: workdrive :: communityConsumer :: save data in zos :: <initiated> ")

            zosStatus = ZosManager.put_object(bucket_name=bucket_name,
                                              key_name=key_name, data_obj=data,
                                              is_pickle_needed=is_pickle, overwrite=True)
            logging.info(f"\n\n *** ZOS RESPONSE *** ------->{zosStatus}")

            logging.info(f"REAS :: communityConsumer :: save communities in zos :: <successfully completed> ")
            return key_name
        except Exception as e:
            logging.exception(
                f"REAS :: workdrive :: communityConsumer :: Exception while writing into zos-DEPENDENCY ISSUE :: {e} ")

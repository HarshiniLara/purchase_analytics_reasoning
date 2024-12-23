"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/04/23

"""
import logging
import pandas as pd
from resources.handlers.zos.zosmanager import ZosManager
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration import constants
import datetime
import numpy as np
class Utils:

    @staticmethod
    def sendResponse(status, code, message=" ", response=[]):
        return {
            "status": status,
            "code": code,
            "message": message,
            "response": response
        }

    @staticmethod
    def get_data_from_zos(config_id, key,is_pickle=False):
        try:
            key_name = str(config_id) + key
            logging.info(f"\n\n The key is \n\n {key_name}\n\n")
            response = ZosManager.get_object(constants.COMMUNITY_BUCKET, key_name,is_pickle_needed=is_pickle)
            logging.info(f"REAS :: Workdrive :: Zos meta :: {response}")
            if response is not None:
                return response
            else:
                return None
        except Exception as e:
            logging.exception(f"REAS :: Workdrive :: Exception occurred while getting from Zos")


    @staticmethod
    def parse_json_into_df(request_json):
        trending_input = pd.DataFrame()
        graph_input_df = pd.DataFrame()
        repeat_input_df = pd.DataFrame()
        try:
            if len(request_json[0]['user'])!=0:
                logging.info(f"REAS :: Workdrive :: Utils :: processing personal trending input :: <initiated>")
                trending_input = pd.json_normalize(request_json, 'user')
                trending_input = trending_input.drop(columns=['action'], axis=1)
                trending_input = trending_input.rename(columns={'file_id': 'File', 'timestamp': 'Timestamp'})
                logging.info(f"REAS :: Workdrive :: Utils :: processing personal trending input :: <completed>")
            else:
                logging.info(f"REAS :: Workdrive :: No personal Activity found for this instance")
                trending_input = pd.DataFrame()
            if len(request_json[0]['community'])!=0:
                logging.info(f"REAS :: Workdrive :: Utils :: community  trending input :: <initiated>")
                community_df = pd.json_normalize(request_json, "community")
                community_df = community_df[['file_info', 'id']]
                # normalize the JSON column
                values_df = pd.json_normalize(community_df['file_info'].apply(pd.Series).stack().reset_index(drop=True))
                # add the id column back to the dataframe
                values_df['id'] = community_df['id'].repeat(community_df['file_info'].str.len()).reset_index(drop=True)
                # merge the normalized data with the original dataframe
                result_df = pd.merge(community_df.drop(columns=['file_info']), values_df, on='id')
                result_df = result_df.drop(columns=['action'], axis=1)
                graph_input_df = result_df.rename(columns={'file_id': 'File', 'timestamp': 'Timestamp'})
                logging.info(f"REAS :: Workdrive :: Utils :: community  trending input :: <completed>")
            else:
                logging.info(f"REAS :: Workdrive :: No Community Info found for this instance")
                graph_input_df = pd.DataFrame()
            if len(request_json[0]['repeat'])!=0:
                logging.info(f"REAS :: Workdrive :: Utils :: repeat suggestions input :: <initiated>")
                column_mapping = {
                       'user_id': [d['user_id'] for d in request_json],
                        "file_id": "file_id",
                        "timestamp": "timestamp",
                        "hour": [f"{i + 1}" for i in range(24)]
                }
                # Create DataFrame
                repeat_input_df = pd.DataFrame(request_json[0]['repeat'])
                repeat_input_df = pd.concat(
                    [repeat_input_df.drop(['hour'], axis=1), pd.DataFrame(repeat_input_df['hour'].tolist(), columns=column_mapping['hour'])], axis=1)
                repeat_input_df = repeat_input_df.rename(columns=column_mapping)
                logging.info(f"REAS :: Workdrive :: Utils :: repeat suggestions input :: <completed>")
            else:
                logging.info(f"REAS :: Workdrive :: No repeat Suggestions Found for current instance")
                repeat_input_df = pd.DataFrame()
            return trending_input, graph_input_df,  repeat_input_df

        except Exception as e:
            logging.exception(f"REAS :: Workdrive :: Utils :: Exception while parsing json into DF :: {e}")


    @staticmethod
    def process_repeat_input(repeat_df):
        try:
            logging.info(f"REAS :: Workdrive :: Utils :: final processing of repeat result :: <initiated>")
            repeat_df = repeat_df.replace(0, np.nan)
            current_hour = datetime.datetime.now().hour
            repeat_df = repeat_df[['file_id',str(current_hour)]]
            filtered_df = repeat_df.dropna()
            repeat_file_list = filtered_df['file_id'][:10].to_list()
            logging.info(f"REAS :: Workdrive :: Utils :: final processing of repeat result :: <completed>")
            return  repeat_file_list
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


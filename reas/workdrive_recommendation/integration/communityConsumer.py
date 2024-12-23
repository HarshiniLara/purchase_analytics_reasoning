"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/04/23

"""
import json
import logging
import time

import pandas as pd
from datetime import datetime
from resources.handlers.data.DatasetProvider import DatasetProvider
from resources.handlers.zos.zosmanager import ZosManager
from resources.rabbitmq.consumer_handler import RabbitMQConsumerHandler
from resources.utils.request_utils import RequestUtil
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration.workdrive_service import WorkDriveService
from resources.utils.app_constants import AppProps


class CommunityConsumer(RabbitMQConsumerHandler):
    def consume(self, message):
        logging.info(f"\n\n ******** CommunityConsumer started. The consumed message is********  \n\n\n{message}\n")
        try:
            consumed_msg = json.loads(message)
            config_id = consumed_msg['config_id']
            community_info_df_path = consumed_msg['data_path']
            is_update = consumed_msg['is_update']
            # dsp = DatasetProvider()
            # community_info_df = dsp.get_pandas_df(community_info_df_path)
            community_info_df = pd.read_csv('/Users/jai-16318/Desktop/WORKDRIVE/16004160_CommunityGraph.csv')
            if is_update:
                logging.info(f"REAS :: workdrive :: communityConsumer :: update community graph ::<initiated>")
                logging.info(f"REAS :: workdrive :: communityConsumer :: retrieving the last run graph from the Zos ")
                last_run_graph = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
                if last_run_graph:
                    updated_community, updated_graph = WorkDriveService.update_community_graph(last_run_graph,
                                                                                               community_info_df)
                    if updated_community is not None:
                        if updated_graph is not None:
                            updated_community_response = Utils.sendResponse("success", "ACCEPTED",
                                                                            "Model Re-Trained Successfully",
                                                                            updated_community)
                            self.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
                                                  is_pickle=False)
                            self.save_data_in_Zos(config_id, updated_graph, constants.GRAPH_KEY_NAME, is_pickle=True)
                            logging.info(
                                f"REAS :: workdrive :: communityConsumer :: update community graph ::<successfull>")
                            self.save_meta_and_callback(config_id, "SUCCESS")
                    else:
                        updated_community_response = Utils.sendResponse("failure", "BAD-REQUEST",
                                                                        "Model Re-Trained un-successfully",
                                                                        [])
                        self.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
                                              is_pickle=False)
                        self.save_meta_and_callback(config_id, "failure")
                        logging.info(
                            f"REAS :: workdrive :: communityConsumer :: update community graph ::<un-successfull>")
                        # Deleting the hdfs file
                        # DatasetProvider.delete_temp_file("MAIL", community_info_df_path)
                else:
                    logging.info(
                        f"REAS :: workdrive :: communityConsumer :: update community graph ::<un-successful :: No training in past>")
                    logging.info(f"REAS :: Workdrive :: communityConsumer :: Model should be Trained before")
                    logging.info(
                        f"REAS :: Workdrive :: communityConsumer :: Exception occurred while retraining the graph :: last run graph is empty :: Model retraining failed")
            else:
                community_df = community_info_df[["creator", "event_by", "action"]]
                community_df.columns = ["Shared_By", "Shared_To", "Action"]
                repeat_df = community_info_df[["event_by", "file_id", "time_stamp"]]
                repeat_df.columns = ["user_id", "file_id", "time_stamp"]
                repeat_data = repeat_df.to_json(orient='records')
                repeat_response = WorkDriveService.get_repeat_files(repeat_data)
                self.save_data_in_Zos(config_id, repeat_response, constants.REBUY_MODEL_KEY,
                                      is_pickle=False)
                logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<initiated>")
                user_communities, graph = WorkDriveService.create_community_graph(community_df)
                if user_communities is not None:
                    if graph is not None:
                        community_response = Utils.sendResponse("success", "ACCEPTED", "Model Trained Successfully",
                                                                user_communities)

                        self.save_data_in_Zos(config_id, community_response, constants.COMMUNITY_KEY_NAME,
                                              is_pickle=False)
                        self.save_data_in_Zos(config_id, graph, constants.GRAPH_KEY_NAME, is_pickle=True)
                        logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<successful>")
                        self.save_meta_and_callback(config_id, "SUCCESS")
                    else:
                        logging.info(
                            f"REAS :: workdrive :: communityConsumer :: create community graph ::<un-successful>")
                        logging.info(f"REAS :: workdrive :: communityConsumer :: graph model returned empty")
                else:
                    self.save_meta_and_callback(config_id, "failure")
                    logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<un-successful>")
                    logging.info(f"REAS :: workdrive :: communityConsumer ::No communities found")

                # Deleting the hdfs file
                # DatasetProvider.delete_temp_file("MAIL", community_info_df_path)

        except Exception as e:
            logging.exception(
                f"REAS :: workdrive :: communityConsumer :: Exception occurred in the Community Consumer. The exception is  :: {e} ")

    # def consume(self, message):
    #     logging.info(f"\n\n ******** CommunityConsumer started. The consumed message is********  \n\n\n{message}\n")
    #     try:
    #         consumed_msg = json.loads(message)
    #         config_id = consumed_msg['config_id']
    #         community_info_df_path = consumed_msg['data_path']
    #         is_update = consumed_msg['is_update']
    #         # dsp = DatasetProvider()
    #         # community_info_df = dsp.get_pandas_df(community_info_df_path)
    #         community_info_df = pd.read_csv('/Users/jai-16318/Desktop/recommendation/File_Shared_WD.csv')
    #         community_df = community_info_df[["creator", "event_by", "action"]]
    #         community_df.columns = ["Shared_By", "Shared_To", "Action"]
    #
    #         if not is_update:
    #             repeat_df = community_info_df[["event_by", "file_id", "time_stamp"]]
    #             repeat_df.columns = ["user_id", "file_id", "time_stamp"]
    #
    #             logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<initiated>")
    #             user_communities, graph = WorkDriveService.create_community_graph(community_df)
    #             if user_communities is not None:
    #                 if graph is not None:
    #                     community_response = Utils.sendResponse("success", "ACCEPTED", "Model Trained Successfully",
    #                                                             user_communities)
    #
    #                     self.save_data_in_Zos(config_id, community_response, constants.COMMUNITY_KEY_NAME,
    #                                           is_pickle=False)
    #                     self.save_data_in_Zos(config_id, graph, constants.GRAPH_KEY_NAME, is_pickle=True)
    #                     logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<successful>")
    #                     self.save_meta_and_callback(config_id, "SUCCESS")
    #                 else:
    #                     logging.info(
    #                         f"REAS :: workdrive :: communityConsumer :: create community graph ::<un-successful>")
    #                     logging.info(f"REAS :: workdrive :: communityConsumer :: graph model returned empty")
    #             else:
    #                 self.save_meta_and_callback(config_id, "failure")
    #                 logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<un-successful>")
    #                 logging.info(f"REAS :: workdrive :: communityConsumer ::No communities found")
    #
    #             # Deleting the hdfs file
    #             # DatasetProvider.delete_temp_file("MAIL", community_info_df_path)
    #         else:
    #             logging.info(f"REAS :: workdrive :: communityConsumer :: update community graph ::<initiated>")
    #             logging.info(f"REAS :: workdrive :: communityConsumer :: retrieving the last run graph from the Zos ")
    #             last_run_graph = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
    #             if last_run_graph:
    #                 updated_community, updated_graph = WorkDriveService.update_community_graph(last_run_graph,
    #                                                                                            community_df)
    #                 if updated_community is not None:
    #                     if updated_graph is not None:
    #                         updated_community_response = Utils.sendResponse("success", "ACCEPTED",
    #                                                                         "Model Re-Trained Successfully",
    #                                                                         updated_community)
    #                         self.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
    #                                               is_pickle=False)
    #                         self.save_data_in_Zos(config_id, updated_graph, constants.GRAPH_KEY_NAME, is_pickle=True)
    #                         logging.info(
    #                             f"REAS :: workdrive :: communityConsumer :: update community graph ::<successfull>")
    #                         self.save_meta_and_callback(config_id, "SUCCESS")
    #                 else:
    #                     updated_community_response = Utils.sendResponse("failure", "BAD-REQUEST",
    #                                                                     "Model Re-Trained un-successfully",
    #                                                                     [])
    #                     self.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
    #                                           is_pickle=False)
    #                     self.save_meta_and_callback(config_id, "failure")
    #                     logging.info(
    #                         f"REAS :: workdrive :: communityConsumer :: update community graph ::<un-successfull>")
    #                     # Deleting the hdfs file
    #                     # DatasetProvider.delete_temp_file("MAIL", community_info_df_path)
    #             else:
    #                 logging.info(
    #                     f"REAS :: workdrive :: communityConsumer :: update community graph ::<un-successful :: No training in past>")
    #                 logging.info(f"REAS :: Workdrive :: communityConsumer :: Model should be Trained before")
    #                 logging.info(
    #                     f"REAS :: Workdrive :: communityConsumer :: Exception occurred while retraining the graph :: last run graph is empty :: Model retraining failed")
    #
    #     except Exception as e:
    #         logging.exception(
    #             f"REAS :: workdrive :: communityConsumer :: Exception occurred in the Community Consumer. The exception is  :: {e} ")

    def save_data_in_Zos(self, config_id, data, key, is_pickle=True):
        key_name = str(config_id) + key
        try:
            logging.info(f"REAS :: workdrive :: communityConsumer :: save communities in zos :: <initiated> ")
            zosStatus = ZosManager.put_object(bucket_name=constants.COMMUNITY_BUCKET, key_name=key_name, data_obj=data,
                                              is_pickle_needed=is_pickle)
            logging.info(f"\n\n *** ZOS RESPONSE *** ------->{zosStatus}")
            logging.info(f"REAS :: communityConsumer :: save communities in zos :: <successfully completed> ")
            # verification purpose
            sample_result = ZosManager.get_object(bucket_name=constants.COMMUNITY_BUCKET, key_name=key_name,
                                                  is_pickle_needed=is_pickle)
            logging.info(f"The saved response is \n\n{sample_result}\n\n")
        except Exception as e:
            logging.exception(
                f"REAS :: workdrive :: communityConsumer :: Exception while writing into zos-DEPENDENCY ISSUE :: {e} ")

    def save_meta_and_callback(self, config_id, model_status):
        try:
            meta_data = {
                "model_info": {
                    "config_id": config_id,
                    "status": model_status,
                    "last_run_time": time.time(),
                    "next_run_time": round(time.time() * 1000) + constants.INTERVAL_TIME
                },
                "request_info": {
                    "url": "http://"
                },
                "action_info": {
                    "authentication_type": "signature",
                    "zgid": "0L"
                }
            }
            meta_key = str(config_id)+constants.COMMUNITY_META_KEY
            self.save_data_in_Zos(config_id, meta_data, meta_key, False)

            logging.info(f"REAS :: communityConsumer :: callback :: <initiated>")
            class_name = "com.zoho.crm.feature.workdrive.callback.callBackListener"

            url = AppProps.APP_PROPS.get('API', 'crmintelligence_url') + "/NotifyService"
            logging.info(f"URL------->{url}")

            params = {
                "className": class_name,
                "zosPath": meta_key
            }
            if RequestUtil.do_http_request(http_method="POST", http_url=url, params=params):
                logging.info(f"REAS :: communityConsumer :: callback :: <completed>")
            else:
                logging.info(f"REAS :: communityConsumer :: callback :: <failed>")
        except Exception as e:
            logging.exception(f"REAS :: Exception occurred  while callback :: {e}")

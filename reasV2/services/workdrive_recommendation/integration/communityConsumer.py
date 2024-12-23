import json
import logging
import pandas as pd
from resources.handlers.data.DatasetProvider import DatasetProvider
from resources.rabbitmq.consumer_handler import RabbitMQConsumerHandler

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration.workdrive_service import \
    WorkDriveService
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.CommunityDetection. \
    Overlapping_community_detection import CommunityDetection


class CommunityConsumer(RabbitMQConsumerHandler):
    def consume(self, message):
        """
            Consumes a message from the work drive queue and processes it to create or update a community.

            Parameters:
            - message (str): The message containing the information to determine the community creation or update.

            Returns:
            None
        """
        logging.info(f"\n\n ******** Community Consumer started. The consumed message is********  \n\n\n{message}\n")
        try:
            consumed_msg = json.loads(message)
            column_names = consumed_msg['column_names']
            config_id = consumed_msg['config_id']
            constants.VIEW = column_names['ACTION_TYPES_COLUMN']['VIEW']
            constants.EDIT = column_names['ACTION_TYPES_COLUMN']['EDIT']
            constants.COMMENT = column_names['ACTION_TYPES_COLUMN']['COMMENT']
            community_info_df_path = consumed_msg['data_path']
            is_update = consumed_msg['is_update']
            dsp = DatasetProvider()
            community_and_repeat_df = dsp.get_pandas_df(community_info_df_path)
            community_and_repeat_df[column_names["ACTION_COLUMN"]].replace({constants.VIEW: 1, constants.EDIT: 2},
                                                                           inplace=True)
            community_and_repeat_df[column_names["ACTION_COLUMN"]].replace(constants.COMMENT, 3, inplace=True)
            community_and_repeat_df[column_names['CREATOR_COLUMN']] = community_and_repeat_df[
                column_names['CREATOR_COLUMN']].astype(str)
            community_and_repeat_df[column_names["EVENT_BY_COLUMN"]] = community_and_repeat_df[
                column_names["EVENT_BY_COLUMN"]].astype(str)
            if is_update == "true":
                self._process_update_community(config_id, community_and_repeat_df, column_names)
            else:
                self._process_create_community(config_id, community_and_repeat_df, column_names)

            # Deleting the hdfs file
            DatasetProvider.delete_temp_file("MAIL", community_info_df_path)
            logging.info(
                f"REAS :: workdrive :: data deleted from HDFS path :: {community_info_df_path}")
        except Exception as e:
            logging.exception(
                f"REAS :: workdrive :: communityConsumer :: Exception in the Community Consumer Exception : {e} ")

    def _process_create_community(self, config_id: int, community_and_repeat_df: pd.DataFrame, column_names: dict):
        logging.info(f"REAS :: workdrive :: create community graph ::<initiated>")
        community_df = community_and_repeat_df[
            [column_names["CREATOR_COLUMN"], column_names["EVENT_BY_COLUMN"], column_names["ACTION_COLUMN"]]]
        community_df.columns = [constants.SHARED_BY_COLUMN, constants.SHARED_TO_COLUMN, constants.ACTION_COLUMN]
        repeat_df = community_and_repeat_df[
            [column_names["EVENT_BY_COLUMN"], column_names["FILE_ID_COLUMN"], column_names["TIME_STAMP_COLUMN"]]]
        repeat_df.columns = [constants.USER_ID_COLUMN, constants.FILE_ID_COLUMN, constants.TIME_STAMP_COLUMN]
        repeat_response = WorkDriveService.get_repeat_files(repeat_df)
        logging.info(f"REAS :: workdrive :: communityConsumer Repeat prediction successful")
        repeat_data_key = Utils.save_data_in_Zos(config_id, repeat_response, constants.WORK_DRIVE_REPEAT_RESULT_kEY,
                                                 is_pickle=False, bucket_name=constants.WORK_DRIVE_REPEAT_RESULT_BUCKET)
        communities_without_weight, graph = WorkDriveService.create_community_graph(community_df)
        communities_with_weight = CommunityDetection.get_scored_community_id_for_users(communities_without_weight, graph)
        if communities_without_weight is not None:
            if graph is not None:
                community_response = Utils.construct_response(constants.SUCCESS_STATUS, constants.SUCCESS_CODE,
                                                              "Model Trained Successfully",
                                                              communities_with_weight)
                Utils.save_data_in_Zos(config_id, community_response, constants.COMMUNITY_KEY_NAME,
                                       is_pickle=False)
                Utils.save_data_in_Zos(config_id, graph, constants.GRAPH_KEY_NAME, is_pickle=True)
                Utils.save_data_in_Zos(config_id, communities_without_weight,
                                       constants.COMMUNITY_KEY_NAME_WITHOUT_WEIGHT, is_pickle=True)
                logging.info(f"REAS :: workdrive :: communityConsumer :: create community graph ::<successful>")
                Utils.callback_to_CrmIntelligence(repeat_data_key)
            else:
                logging.info(f"REAS :: workdrive :: create community <unsuccessful> :: graph model returned empty")
        else:
            logging.info(f"REAS :: workdrive :: create community <unsuccessful> :: No communities found")

    def _process_update_community(self, config_id: int, community_info_df: pd.DataFrame, column_names: dict):
        community_df = community_info_df[
            [column_names["CREATOR_COLUMN"], column_names["EVENT_BY_COLUMN"], column_names["ACTION_COLUMN"]]]
        community_df.columns = [constants.SHARED_BY_COLUMN, constants.SHARED_TO_COLUMN, constants.ACTION_COLUMN]
        logging.info(f"REAS :: workdrive :: communityConsumer :: update community graph ::<initiated>")
        last_run_graph = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
        if last_run_graph:
            updated_community_without_weight, updated_graph = WorkDriveService.update_community_graph(last_run_graph,
                                                                                                      community_df)
            updated_community_with_weight = CommunityDetection.get_scored_community_id_for_users(
                updated_community_without_weight, updated_graph)
            if updated_community_without_weight is not None:
                if updated_graph is not None:
                    updated_community_response = Utils.construct_response(constants.SUCCESS_STATUS,
                                                                          constants.SUCCESS_CODE,
                                                                          "Model Re-Trained Successfully",
                                                                          updated_community_with_weight)
                    Utils.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
                                           is_pickle=False)
                    Utils.save_data_in_Zos(config_id, updated_graph, constants.GRAPH_KEY_NAME, is_pickle=True)
                    Utils.save_data_in_Zos(config_id, updated_community_without_weight,
                                           constants.COMMUNITY_KEY_NAME_WITHOUT_WEIGHT, is_pickle=True)
                    logging.info(f"REAS :: workdrive :: update community graph :: <successful>")
                    Utils.callback_to_CrmIntelligence(f"update/{config_id}/success")
            else:
                updated_community_response = Utils.construct_response("failure", "BAD-REQUEST",
                                                                      "Model Re-Trained un-successfully",
                                                                      [])
                Utils.save_data_in_Zos(config_id, updated_community_response, constants.COMMUNITY_KEY_NAME,
                                       is_pickle=False)
                logging.info(
                    f"REAS :: workdrive :: communityConsumer :: update community graph ::<un-successful>")
                Utils.callback_to_CrmIntelligence(f"update/{config_id}/failure")
        else:
            logging.info(f"REAS :: Workdrive :: <un-successful :: No training in past>")

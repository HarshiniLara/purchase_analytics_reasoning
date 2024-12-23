"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/04/23

"""
import json
import logging
import time

import pandas as pd

from resources.handlers.zos.zosmanager import ZosManager
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.CommunityDetection.Overlapping_community_detection import \
    getCommunities, updateGraph, remove_nodes
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat import Constants
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Repeat.Light_Repeat import \
    rebuyRecommendationTrain
from src.PurchaseAnalytics.reas.workdrive_recommendation.ml.algorithms.Trending.TrendingFiles import get_trending


class WorkDriveService:

    @staticmethod
    def create_community_graph(requested_df):
        logging.info(f"REAS :: WorkDriveService :: create_community_graph :: method call")
        if requested_df is not None:
            if not requested_df.empty:
                try:
                    logging.info(f"REAS :: WorkDriveService :: create community graph :: <initiated>")
                    user_communities, community_graph = getCommunities(requested_df)
                    logging.info(f"REAS :: WorkDriveService :: create community graph :: <completed>")
                    return user_communities, community_graph
                except Exception as e:
                    logging.exception(f"REAS :: WorkDriveService :: Exception while creating community graph :: {e}")
                    return None, None
            else:
                logging.info(f"REAS :: WorkDriveService :: No rows found in the given Dataset")
                return None, None
        else:
            logging.info(f"REAS :: WorkDriveService :: NONE TYPE or No rows found in the given Dataset")
            return None, None

    @staticmethod
    def update_community_graph(graph,requested_df):
        logging.info(f"REAS :: WorkDriveService :: update_community_graph :: method call")
        if graph is not None:
            if not requested_df.empty:
                try:
                    logging.info(f"REAS :: WorkDriveService :: update community graph :: <initiated>")
                    logging.info(f"\n\n\n inside{graph} \n\n\n  {requested_df}\n\n")
                    # graph = requested_df['response']
                    user_communities, community_graph = updateGraph(graph,requested_df)
                    logging.info(f"\n\n\n outside{user_communities} \n\n\n  {community_graph}\n\n")
                    logging.info(f"REAS :: WorkDriveService :: update community graph :: <completed>")
                    return user_communities, community_graph
                except Exception as e:
                    logging.exception(f"REAS :: WorkDriveService :: Exception while updating community graph :: {e}")
                    return None, None
            else:
                logging.info(f"REAS :: WorkDriveService :: No rows found in the given Dataset")
                return None, None
        else:
            logging.info(f"REAS :: WorkDriveService :: Graph is not present  ")
            return None, None

    @staticmethod
    def get_community_results(config_id):
        logging.info(f"REAS :: WorkDriveService :: get_community_results :: method call")
        try:

            response = Utils.get_data_from_zos(config_id,constants.COMMUNITY_KEY_NAME,False)
            if response is not None:
                logging.info(f"REAS :: WorkDriveService :: get_community_results :: results retrieved from the Zos")
                return response
            else:
                return Utils.sendResponse("failure","BAD-REQUEST","DEPENDENCY_ISSUE")
        except Exception as e:
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)


    @staticmethod
    def get_repeat_files(request_json):
        try:
            logging.info(f"REAS :: WorkDriveService :: get_repeat_files :: <method call>")
            logging.info(f">>>>>>>>>>>>\n\n\n\n{type(request_json)}\n\n\n\n")
            if not isinstance(request_json, str):
                request_json = json.dumps(request_json)
            logging.info(f">>>>>>>>>>>>\n\n\n\n{type(request_json)}\n\n\n\n")

            repeat_input_df = pd.read_json(request_json, orient='records')
            repeat_input_df.rename(columns={"user_id": Constants.USER_ID_COLUMN, "file_id": Constants.PRODUCT_ID_COLUMN,
                                            "time_stamp": Constants.TIMESTAMP_COLUMN}, inplace=True)
            repeat_input_df = repeat_input_df.dropna()
            repeat_input_df[Constants.TIMESTAMP_COLUMN] = pd.to_datetime(repeat_input_df[Constants.TIMESTAMP_COLUMN], unit='s', errors='coerce')
            logging.info(f"REAS :: WorkDriveService :: loading model from ZOS :: <initiated>")
            logging.info(f"REAS :: WorkDriveService :: loading model from ZOS :: <successful>")
            logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: <initiated>")
            logging.info(f"REAS :: WorkDriveService :: The input df for model is :: \n\n{repeat_input_df}\n\n")
            start_time = time.time()
            result = rebuyRecommendationTrain(repeat_input_df)
            if not result.empty:
                logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: <completed>")
                result_json = result.to_json(orient='records')
                result_json = json.loads(result_json)
                end_time = time.time()
                logging.info(f"REAS :: WorkDriveService :: total time taken for repeat is :: \n\n{end_time - start_time}\n\n")
                return Utils.sendResponse("success", "ACCEPTED", "Repeat Prediction successful", result_json)
            else:
                logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: No result for the Given data set")
                return Utils.sendResponse("success", "ACCEPTED", "Repeat Prediction successful", "No result for the Given data set")
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveService :: Exception occurred while running repeat ::{e}")
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @staticmethod
    def get_final_result(request_json):
        try:
            logging.info(f"REAS :: WorkDriverService :: getting final result :: <method call>")
            trending_input_df, graph_input_df, repeat_input_df = Utils.parse_json_into_df(request_json)
            if not trending_input_df.empty:
                personal_trending_file = get_trending(trending_input_df)
                personal_trending_file_list = personal_trending_file[['File']]
                personal_trending_file_list = personal_trending_file_list.rename(columns={'File': 'file_id'})
                personal_trending_file_list = personal_trending_file_list['file_id'][:10].tolist()
            else:
                logging.info(f"REAS :: WorkdriveService :: No personal trending files found ")
                personal_trending_file_list = []

            if not graph_input_df.empty:
                community_trending_file = get_trending(graph_input_df)
                community_trending_file_list = community_trending_file[['File']]
                community_trending_file_list = community_trending_file_list.rename(columns={'File': 'file_id'})
                community_trending_file_list = community_trending_file_list['file_id'][:10].tolist()
            else:
                logging.info(f"REAS :: WorkdriveService :: No community trending files found ")
                community_trending_file_list = []

            if not repeat_input_df.empty:
                repeat_result_list = Utils.process_repeat_input(repeat_input_df)
            else:
                logging.info(f"REAS :: WorkdriveService :: No repeat suggestions files found ")
                repeat_result_list = []

            final_result_list = Utils.get_ranked_list(personal_trending_file_list,community_trending_file_list,repeat_result_list)
            # final_result_list = np.random.permutation(final_result_list)
            logging.info(f"REAS :: WorkdriveService ::The final result are \n\n\n\n {final_result_list}")
            return Utils.sendResponse("success","ACCEPTED","Prediction successful", final_result_list)
        except Exception as e:
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @staticmethod
    def delete_graph(config_id):
        try:
            logging.info(f"REAS :: WorkDriverService :: delete graph :: <method call>")

            res = Utils.get_data_from_zos(config_id,constants.COMMUNITY_KEY_NAME,False)
            logging.info(f" The values of get is \n\n\n\n{res}")
            if res is not None:
                key_name = str(config_id)+constants.COMMUNITY_KEY_NAME
                if ZosManager.delete_all_objects(constants.COMMUNITY_BUCKET,key_name):
                    return Utils.sendResponse("success","ACCEPTED","Complete Community deleted successfully")
                else:
                    return Utils.sendResponse("failure", "REJECTED", "DEPENDENCY-ISSUE")
            else:
                return Utils.sendResponse("failure","REJECTED","No communities found for the given config_id")
        except Exception as e:
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @staticmethod
    def delete_node(request_json):
        logging.info(f"REAS :: WorkDriverService :: delete_node :: <method call>")
        if 'config_id'  in request_json and 'user_list'  in request_json:
            config_id = request_json['config_id']
            user_list = request_json['user_list']
            logging.info(f"\n\n The {config_id} \n\n {user_list}" )
            graph_in_zos = Utils.get_data_from_zos(config_id,constants.GRAPH_KEY_NAME,True)
            if graph_in_zos is not None:
                logging.info(f"REAS :: WorkDriverService :: Last Run Graph found for this config_id" )
                try:
                    upated_graph = remove_nodes(graph_in_zos,user_list)
                    key_name= str(config_id)+constants.GRAPH_KEY_NAME
                    if ZosManager.put_object(constants.COMMUNITY_BUCKET,key_name,data_obj=upated_graph,is_pickle_needed=True):
                        return Utils.sendResponse("success", "ACCEPTED", "Given Node is deleted successfully")

                    else:
                        return Utils.sendResponse("failure", "REJECTED", "DEPENDENCY-ISSUE")
                except Exception as e:
                    logging.exception(f"Exception while deleting node ,{e}")
                    return Utils.sendResponse("failure", "REJECTED", "unknown-failure" )

            else:
                return Utils.sendResponse("failure", "REJECTED", "No communities found for the given config_id")
        else:
            return Utils.sendResponse("failure", "REJECTED", "INVALID-REQUEST")

    @classmethod
    def get_community_and_repeat(cls, request_data, config_id):
        request_data['config_id'] = config_id
        # dsp = DatasetProvider()
        # combined_df = dsp.get_pandas_df(community_info_df_path)
        combined_df = pd.read_csv('/Users/jai-16318/Desktop/recommendation/workdrive/workdrive.csv')
        repeat_df = combined_df[["event_by", "file_id", "time_stamp"]]
        repeat_df.columns = ["user_id", "file_id", "time_stamp"]
    #     community_response = call_to_consumer(repeat_df)
    #     repeat_response = WorkDriveService.get_repeat_files(repeat_df)
    #
    #
    # def call_to_consumer(self,repeat_df):
    #     config_id = request_json['config_id']
    #     graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
    #     if not graph_in_zos:
    #         logging.info(f"REAS :: WorkDriveController :: create community call ")
    #             create_request_data = {
    #                 "config_id": config_id,
    #                 "data_path": data_path,
    #                 "is_update": False
    #             }
    #             create_message = json.dumps(create_request_data)
    #             if Publisher.publish(constants.COMMUNITY_QUEUE, create_message):
    #                 logging.info(
    #                     f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The published message is {create_message}  \n\n")
    #                 return Utils.sendResponse("success", "ACCEPTED", "Model Training scheduled")
    #             else:
    #                 return Utils.sendResponse("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")








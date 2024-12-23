import json
import logging
import time
from datetime import datetime
import pandas as pd

from resources.handlers.zos.zosmanager import ZosManager
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.CommunityDetection.Overlapping_community_detection import \
    CommunityDetection

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Ranking import get_ranked_results
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat import Light_Repeat_Constants
from resources.rabbitmq import Publisher
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat.Light_Repeat import LightRepeat
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Trending.TrendingFiles import TrendAnalyzer


class WorkDriveService:

    @staticmethod
    def create_community_graph(requested_df: pd.DataFrame):
        """
        TO create community graph using input interaction Data Frame

        Parameters:
            - requested_df (pandas Data Frame): Interaction Dataframe

        Returns:
            - list of communities and Graph
        """
        logging.info(f"REAS :: WorkDriveService :: create_community_graph :: method call")
        if requested_df is not None:
            if not requested_df.empty:
                try:
                    logging.info(f"REAS :: WorkDriveService :: create community graph :: <initiated>")
                    user_communities, community_graph = CommunityDetection.getCommunities(requested_df)
                    # user_communities, community_graph = get_scored_community_for_user(user_communities,
                    # community_graph)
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
    def update_community_graph(graph, requested_df):
        """
                TO Update community graph using input interaction Data Frame and previously created Graph

                Parameters:
                    - requested_df (pandas Data Frame): Interaction Dataframe
                    - Graph (networkx.Graph): Graph representing relationships.

                Returns:
                    - list of communities and Graph
                """
        logging.info(f"REAS :: WorkDriveService :: update_community_graph :: method call")
        if graph is not None:
            if not requested_df.empty:
                try:
                    logging.info(f"REAS :: WorkDriveService :: update community graph :: <initiated>")
                    user_communities, community_graph = CommunityDetection.updateGraph(graph, requested_df)
                    # user_communities, community_graph = get_scored_community_for_user(user_communities,
                    # community_graph)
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
    def get_community_results(config_id: int) -> dict:
        """
        Fetch community results from zos based on given config id

        Parameter:
           - config_id (int) : to generate zos key
        """
        logging.info(f"REAS :: WorkDriveService :: get_community_results :: method call")
        try:
            response = Utils.get_data_from_zos(config_id, constants.COMMUNITY_KEY_NAME, False)
            if response is not None:
                logging.info(f"REAS :: WorkDriveService :: get_community_results :: results retrieved from the Zos")
                return response
            else:
                return Utils.construct_response("failure", "BAD-REQUEST", "DEPENDENCY_ISSUE")
        except Exception as e:
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @staticmethod
    def get_repeat_files(repeat_input_df: pd.DataFrame) -> dict:
        """
        Gets repeat input data and process rebuy recommendation algorithm.
        Parameters:
            -repeat_input_df : pandas DataFrame containing rows ['user_id', 'file_id', 'time_stamp']
        Returns:
            -return result as json and list of 24 numbers for each file indicating probability of opening those files
        """
        try:
            logging.info(f"REAS :: WorkDriveService :: get_repeat_files :: <method call>")
            repeat_input_df.rename(columns={"user_id": Light_Repeat_Constants.USER_ID_COLUMN, "file_id": Light_Repeat_Constants.PRODUCT_ID_COLUMN,
                                            "time_stamp": Light_Repeat_Constants.TIMESTAMP_COLUMN}, inplace=True)
            repeat_input_df = repeat_input_df.dropna()
            repeat_input_df[Light_Repeat_Constants.TIMESTAMP_COLUMN] = pd.to_datetime(repeat_input_df[Light_Repeat_Constants.TIMESTAMP_COLUMN],
                                                                         unit='ms', errors='coerce')
            logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: <initiated>")
            start_time = time.time()
            repeat_obj = LightRepeat()
            result = repeat_obj.rebuyRecommendationTrain(repeat_input_df)
            if not result.empty:
                logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: <completed>")
                result_json = result.to_json(orient='records')
                result_json = json.loads(result_json)
                end_time = time.time()
                logging.info(
                    f"REAS :: WorkDriveService :: total time taken for repeat is :: \n\n{end_time - start_time}\n\n")
                return Utils.construct_response("success", "ACCEPTED", "Repeat Prediction successful", result_json)
            else:
                logging.info(f"REAS :: WorkDriveService :: Repeat Prediction :: No result for the Given data set")
                return Utils.construct_response("success", "ACCEPTED", "Repeat Prediction successful",
                                                "No result for the Given data set")
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveService :: Exception occurred while running repeat ::{e}")
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @staticmethod
    def get_final_files_suggestion(request_json) -> dict:
        """
        process final file suggestion for the given request json
        Parameter:
           - request_json - contains community, trending, repeat results with weightage
        Returns:
            Response dictionary with status, code and Results(list of file ids) in key response
        """
        try:
            logging.info(f"REAS :: WorkDriverService :: getting final result :: <method call>")
            personal_trending_df, community_trending_df, repeat_input_df = WorkDriveService.parse_json_into_df(request_json)
            personal_trending_df[constants.CODE] = constants.PERSONAL_TRENDING_CODE
            community_trending_df[constants.CODE] = constants.COMMUNITY_TRENDING_CODE
            personal_and_community_df = pd.concat([personal_trending_df, community_trending_df])
            if not personal_and_community_df.empty:
                personal_and_community_input = personal_and_community_df.copy()
                personal_trending_df = TrendAnalyzer.trending(personal_and_community_input)
                personal_and_community_input = personal_and_community_input.drop_duplicates(subset="File", keep="first")
                personal_trending_df = pd.merge(personal_and_community_input, personal_trending_df, on="File",
                                                how="inner")
                personal_trending_df.rename(columns={"File": "File_ID"}, inplace=True)

            else:
                logging.info(f"REAS :: WorkdriveService :: No personal trending files found ")

            if not repeat_input_df.empty:
                repeat_input_df.rename(columns={"file_id": "File_ID", "timestamp": "nextBuyTime"}, inplace=True)
                repeat_input_df['24_hours'] = repeat_input_df.iloc[:, 2:].values.tolist()
                repeat_input_df.drop(repeat_input_df.columns[2:26], axis=1, inplace=True)
            else:
                logging.info(f"REAS :: WorkdriveService :: No repeat suggestions files found ")
            final_result_list = None
            current_time = time.time()
            current_datetime = datetime.fromtimestamp(current_time)
            hours = current_datetime.strftime('%H')
            final_result_list = get_ranked_results(repeat_input_df, personal_trending_df, pd.DataFrame(), int(hours))
            n_recommendations = request_json[0].get("n_recommendations")
            if n_recommendations is None:
                n_recommendations = constants.N_RECOMMENDATIONS
            if final_result_list is not None and len(final_result_list) > 0:
                final_result_list = final_result_list[:n_recommendations] if n_recommendations is not None and len(final_result_list) > n_recommendations else final_result_list
                logging.info(f"REAS :: WorkdriveService :: The final result length is {len(final_result_list)}")
            return Utils.construct_response("success", "ACCEPTED", "Prediction successful", final_result_list)
        except Exception as e:
            logging.exception(f"REAS :: WorkdriveService :: exception  :: {e}")
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, "Unexpected error "
                                                                                              "occurred")

    @staticmethod
    def delete_graph(config_id: int) -> dict:
        """
        To delete complete graph for the given config id
        Parameter:
           - config_id - id to generate zos key
        Returns:
            Response dictionary with status, code and response message
        """
        try:
            logging.info(f"REAS :: WorkDriverService :: delete graph :: <method call>")
            res = Utils.get_data_from_zos(config_id, constants.COMMUNITY_KEY_NAME, False)
            if res is not None:
                community_key_with_weight = f"{config_id}{constants.COMMUNITY_KEY_NAME}"
                graph_key = f"{config_id}{constants.GRAPH_KEY_NAME}"
                community_key_without_weight = f"{config_id}{constants.COMMUNITY_KEY_NAME_WITHOUT_WEIGHT}"
                community_with_weight_is_deleted = ZosManager.delete_all_objects(constants.BUCKET_NAME,
                                                                                 community_key_with_weight)
                community_without_weight_is_deleted = ZosManager.delete_all_objects(constants.BUCKET_NAME,
                                                                                    community_key_without_weight)
                community_graph_is_deleted = ZosManager.delete_all_objects(constants.BUCKET_NAME, graph_key)
                if community_with_weight_is_deleted and community_without_weight_is_deleted and community_graph_is_deleted:
                    return Utils.construct_response("success", "ACCEPTED", "Complete Community deleted successfully")
                else:
                    return Utils.construct_response("failure", "REJECTED", "DEPENDENCY-ISSUE")
            else:
                return Utils.construct_response("failure", "REJECTED", "No communities found for the given config_id")
        except Exception as e:
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @staticmethod
    def delete_node(request_json: dict) -> dict:
        """
        To delete given node from graph for the given config id
        Parameter:
           - config_id - id to generate zos key
        Returns:
            Response dictionary with status, code and response message
        """
        logging.info(f"REAS :: WorkDriverService :: delete_node :: <method call>")
        if 'config_id' in request_json and 'user_list' in request_json:
            config_id = request_json['config_id']
            user_list = request_json['user_list']
            graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
            communities_without_weight = Utils.get_data_from_zos(config_id, constants.COMMUNITY_KEY_NAME_WITHOUT_WEIGHT,
                                                                 True)
            if graph_in_zos is not None:
                logging.info(f"REAS :: WorkDriverService :: Last Run Graph found for this config_id")
                try:
                    new_communities_without_weight, updated_graph = CommunityDetection.remove_nodes(graph_in_zos,
                                                                                                    user_list,
                                                                                                    communities_without_weight)
                    new_communities_with_weight = CommunityDetection.get_scored_community_id_for_users(
                        new_communities_without_weight,
                        updated_graph)
                    updated_community_response = Utils.construct_response("success", "ACCEPTED",
                                                                          "Model Re-Trained Successfully",
                                                                          new_communities_with_weight)
                    key_name = str(config_id) + constants.GRAPH_KEY_NAME
                    community_key_name = str(config_id) + constants.COMMUNITY_KEY_NAME
                    community_key_name_without_weight = str(config_id) + constants.COMMUNITY_KEY_NAME_WITHOUT_WEIGHT
                    if ZosManager.put_object(constants.BUCKET_NAME, key_name, data_obj=updated_graph,
                                             is_pickle_needed=True, overwrite=True) and ZosManager.put_object(
                        constants.BUCKET_NAME, community_key_name, data_obj=updated_community_response,
                        is_pickle_needed=False, overwrite=True) and ZosManager.put_object(constants.BUCKET_NAME,
                                                                                          community_key_name_without_weight,
                                                                                          data_obj=new_communities_without_weight,
                                                                                          is_pickle_needed=True,
                                                                                          overwrite=True):
                        return Utils.construct_response("success", "ACCEPTED", "Given Node is deleted successfully")

                    else:
                        return Utils.construct_response("failure", "REJECTED", "DEPENDENCY-ISSUE")
                except Exception as e:
                    logging.exception(f"Exception while deleting node ,{e}")
                    return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

            else:
                return Utils.construct_response("failure", "REJECTED", "No communities found for the given config_id")
        else:
            return Utils.construct_response("failure", "REJECTED", "INVALID-REQUEST")

    @staticmethod
    def parse_json_into_df(request_json):
        trending_input = pd.DataFrame()
        graph_input_df = pd.DataFrame()
        repeat_input_df = pd.DataFrame()
        if request_json is None or len(request_json) == 0:
            logging.info(f"REAS :: Workdrive :: can not pre process input :: input is None or empty")
            return trending_input, graph_input_df, repeat_input_df
        try:
            if len(request_json[0]['user']) != 0:
                logging.info(f"REAS :: Workdrive :: Utils :: processing personal trending input :: <initiated>")
                trending_input = pd.json_normalize(request_json, 'user')
                trending_input = trending_input.drop(columns=['action'], axis=1)
                trending_input = trending_input.rename(columns={'file_id': 'File', 'timestamp': 'Timestamp'})
                logging.info(f"REAS :: Workdrive :: Utils :: processing personal trending input :: <completed>")
            else:
                logging.info(f"REAS :: Workdrive :: No personal Activity found for this instance")
                trending_input = pd.DataFrame()
            if len(request_json[0]['community']) != 0:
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
            if len(request_json[0]['repeat']) != 0:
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
                    [repeat_input_df.drop(['hour'], axis=1),
                     pd.DataFrame(repeat_input_df['hour'].tolist(), columns=column_mapping['hour'])], axis=1)
                repeat_input_df = repeat_input_df.rename(columns=column_mapping)
                logging.info(f"REAS :: Workdrive :: Utils :: repeat suggestions input :: <completed>")
            else:
                logging.info(f"REAS :: Workdrive :: No repeat Suggestions Found for current instance")
                repeat_input_df = pd.DataFrame()
            return trending_input, graph_input_df, repeat_input_df

        except Exception as e:
            logging.exception(f"REAS :: Workdrive :: Utils :: Exception while parsing json into DF :: {e}")
            return trending_input, graph_input_df, repeat_input_df

    @staticmethod
    def publish_create_message(request_json):
        try:
            logging.info(f"\n\n <create community call to consumer>\n\n")
            if 'config_id' in request_json:
                config_id = request_json['config_id']
                graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
                if not graph_in_zos:
                    logging.info(f"REAS :: WorkDriveController :: create community call ")
                    if 'data_path' in request_json and 'column_names' in request_json:
                        data_path = request_json['data_path']
                        column_names = request_json['column_names']
                        create_request_data = {
                            "config_id": config_id,
                            "data_path": data_path,
                            'column_names': column_names,
                            "is_update": "false"
                        }
                        create_message = json.dumps(create_request_data)
                        if Publisher.publish(constants.COMMUNITY_QUEUE, create_message):
                            logging.info(
                                f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The "
                                f"published message is {create_message}  \n\n")
                            return Utils.construct_response("success", "ACCEPTED", "Model Training scheduled")
                        else:
                            return Utils.construct_response("failure", "NOT_ACCEPTED", "CONSUMER DOWN")
                    else:
                        return Utils.construct_response("failure", "BAD-REQUEST", "Insufficient param in request body")

                else:
                    return Utils.construct_response("success", "ACCEPTED", "Model Training Already scheduled")
            else:
                return Utils.construct_response("failure", "BAD-REQUEST", "`config_id` param not found ")

        except Exception as e:
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @staticmethod
    def publish_update_message(request_json: dict) -> dict:
        try:
            logging.info(f" update call to consumer ")
            if 'config_id' in request_json:
                config_id = request_json['config_id']
                graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)

                if not graph_in_zos:
                    return Utils.construct_response("failure", "BAD-REQUEST", f'Model should be Trained before')
                else:
                    logging.info(f"REAS :: WorkDriveController :: update community call ")
                    if 'data_path' in request_json and 'column_names' in request_json:
                        data_path = request_json['data_path']
                        column_names = request_json['column_names']
                        update_request_data = {
                            'column_names': column_names,
                            "config_id": config_id,
                            "data_path": data_path,
                            "is_update": "true"
                        }
                        update_message = json.dumps(update_request_data)
                        if Publisher.publish(constants.COMMUNITY_QUEUE, update_message):
                            logging.info(
                                f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The "
                                f"published message is {update_message}  \n\n")
                            return Utils.construct_response("success", "ACCEPTED", "Model Re-Training scheduled")
                        else:
                            return Utils.construct_response("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")
                    else:
                        return Utils.construct_response("failure", "BAD-REQUEST", "Insufficient param in request body")
            else:
                return Utils.construct_response("failure", "BAD-REQUEST", "`config_id` param not found ")
        except Exception as e:
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)



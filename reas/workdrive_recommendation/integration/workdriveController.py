"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/04/23

"""
import json
import logging

import cherrypy

from resources.handlers.zos.zosmanager import ZosManager
from resources.rabbitmq import Publisher
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reas.workdrive_recommendation.integration.workdrive_service import WorkDriveService


class WorkDriveController:
    logging.info(f"\n\n----Work-Drive API STARTS ----\n\n")

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST', 'PUT'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def create_community_and_bulk_repeat(self, config_id):
        try:
            logging.info(f"\n\n----Create Community and bulk Repeat \n\n")
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = self.call_to_consumer(request_data)
            return response
        except Exception as e:
            logging.exception(f"Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST', 'PUT'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def update_community(self, config_id):
        try:
            logging.info(f"\n\n----update Community \n\n")
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = self.update_call_to_consumer(request_data)
            return response
        except Exception as e:
            logging.exception(f"Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST', 'PUT'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def put_ZOS(self):
        try:
            file_path = '/Users/jai-16318/Desktop/logo/interaction_model'
            with open(file_path, 'r') as file:
                file_contents = file.read()

                if ZosManager.put_object("Zoholics", "zoho_products", data_obj=file_contents,
                                     is_pickle_needed=True):
                    cherrypy.response.status = 400
                    return Utils.sendResponse("success", "ACCEPTED", "SUCCESSFULLY ADDED TO ZOS")
                cherrypy.response.status = 500
                return Utils.sendResponse("FAILURE", "error in accessing zos")
        except Exception as e:
            logging.exception(f"Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['GET'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def get_community(self, config_id):
        logging.info(f"\n\n----get Community \n\n")
        try:
            # request_data = cherrypy.request.json
            # config_id = request_data['config_id']
            request_data = {
                "config_id": config_id
            }
            response = Utils.get_data_from_zos(config_id, constants.COMMUNITY_KEY_NAME)

            logging.info(f"\n\n\n\n ********** response ************ \n\n\n{response}\n\n\n")
            if response is None or response['status'] == 'failure':
                response = Utils.sendResponse("failure", "BAD_REQUEST", "config_id not found", "INVALID_CONFIG_ID")
                return response
            else:
                logging.info(f"REAS :: WorkDriveService :: get_community_results :: results retrieved from the Zos")
                return response

        except Exception as e:
            logging.exception(f"REAS :: WorkDriveService :: Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def repeat_suggestions(self):
        logging.info(f"\n\n----get repeat suggestions \n\n")
        try:
            request_data = cherrypy.request.json
            logging.info(f"The Request Data is \n\n{request_data}\n\n")
            response = WorkDriveService.get_repeat_files(request_data)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def process_community_and_repeat(self, config_id):
        logging.info(f"\n\n----process community and repeat suggestions \n\n")
        try:
            request_data = cherrypy.request.json
            logging.info(f"The Request Data is \n\n{request_data}\n\n")
            response = WorkDriveService.get_community_and_repeat(request_data, config_id)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while processing community and "
                              f"repeat suggestions ::{e} ")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['DELETE'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def delete_community(self, config_id):
        logging.info(f"\n\n----delete graph \n\n")
        try:
            # request_data = cherrypy.request.json
            logging.info(f"The Request Data is \n\n{config_id}\n\n")
            response = WorkDriveService.delete_graph(config_id)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def delete_node(self, config_id):
        logging.info(f"\n\n----delete node \n\n")
        try:
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = WorkDriveService.delete_node(request_data)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def process_file_suggestions(self):
        logging.info(f"\n\n   ---- get_file_suggestions \n\n")
        try:
            request_data = cherrypy.request.json
            logging.info(f"The Request Data is \n\n{request_data}\n\n")
            response = WorkDriveService.get_final_result(request_data)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred suggesting files ::{e} ")
            cherrypy.response.status = 500
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    def call_to_consumer(self, request_json):
        try:
            logging.info(f"\n\n <call to consumer>\n\n")
            if 'config_id' in request_json:
                config_id = request_json['config_id']
                graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
                if not graph_in_zos:
                    logging.info(f"REAS :: WorkDriveController :: create community call ")
                    if 'data_path' in request_json:
                        data_path = request_json['data_path']
                        create_request_data = {
                            "config_id": config_id,
                            "data_path": data_path,
                            "is_update": False
                        }
                        create_message = json.dumps(create_request_data)
                        if Publisher.publish(constants.COMMUNITY_QUEUE, create_message):
                            logging.info(
                                f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The published message is {create_message}  \n\n")
                            return Utils.sendResponse("success", "ACCEPTED", "Model Training scheduled")
                        else:
                            return Utils.sendResponse("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")
                    else:
                        return Utils.sendResponse("failure", "BAD-REQUEST", "`data_path` param not found ")

                else:
                    return Utils.sendResponse("success", "ACCEPTED", "Model Training Already scheduled")
            else:
                return Utils.sendResponse("failure", "BAD-REQUEST", "`config_id` param not found ")

        except Exception as e:
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

    def update_call_to_consumer(self, request_json):
        try:
            logging.info(f"\n\n <call to consumer>\n\n")
            if 'config_id' in request_json:
                config_id = request_json['config_id']
                graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
                if not graph_in_zos:
                    return Utils.sendResponse("failure", "BAD-REQUEST", f'Model should be Trained before')
                else:
                    logging.info(f"REAS :: WorkDriveController :: update community call ")
                    if 'data_path' in request_json:
                        data_path = request_json['data_path']
                        update_request_data = {
                            "config_id": config_id,
                            "data_path": data_path,
                            "is_update": True,
                        }
                        update_message = json.dumps(update_request_data)
                        if Publisher.publish(constants.COMMUNITY_QUEUE, update_message):
                            logging.info(
                                f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The published message is {update_message}  \n\n")
                            return Utils.sendResponse("success", "ACCEPTED", "Model Re-Training scheduled")
                        else:
                            return Utils.sendResponse("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")
                    else:
                        return Utils.sendResponse("failure", "BAD-REQUEST", "`data_path` param not found ")
            else:
                return Utils.sendResponse("failure", "BAD-REQUEST", "`config_id` param not found ")
        except Exception as e:
            return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)



    # def call_to_consumer(self, request_json):
    #     try:
    #         logging.info(f"\n\n <call to consumer>\n\n")
    #         if 'config_id' in request_json:
    #             config_id = request_json['config_id']
    #             graph_in_zos = Utils.get_data_from_zos(config_id, constants.GRAPH_KEY_NAME, True)
    #             if not graph_in_zos:
    #                 logging.info(f"REAS :: WorkDriveController :: create community call ")
    #                 if 'data_path' in request_json:
    #                     data_path = request_json['data_path']
    #                     create_request_data = {
    #                         "config_id": config_id,
    #                         "data_path": data_path,
    #                         "is_update": False
    #                     }
    #                     create_message = json.dumps(create_request_data)
    #                     if Publisher.publish(constants.COMMUNITY_QUEUE, create_message):
    #                         logging.info(f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The published message is {create_message}  \n\n")
    #                         return Utils.sendResponse("success", "ACCEPTED", "Model Training scheduled")
    #                     else:
    #                         return Utils.sendResponse("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")
    #                 else:
    #                     return Utils.sendResponse("failure", "BAD-REQUEST", "`data_path` param not found ")
    #
    #             else:
    #                 logging.exception(f"REAS :: WorkDriveController :: update community call ")
    #                 if 'data_path' in request_json:
    #                     data_path = request_json['data_path']
    #                     update_request_data ={
    #                         "config_id": config_id,
    #                         "data_path": data_path,
    #                         "is_update": True,
    #                     }
    #                     update_message = json.dumps(update_request_data)
    #                     if Publisher.publish(constants.COMMUNITY_QUEUE, update_message):
    #                         logging.info(f"\n\n Message published successfully in '{constants.COMMUNITY_QUEUE}' queue.\n The published message is {update_message}  \n\n")
    #                         return Utils.sendResponse("success", "ACCEPTED", "Model Re-Training scheduled")
    #                     else:
    #                         return Utils.sendResponse("failure", "NOT_ACCEPTED", "DEPENDENCY-ISSUE")
    #                 else:
    #                     return Utils.sendResponse("failure", "BAD-REQUEST", "`data_path` param not found ")
    #         else:
    #             return Utils.sendResponse("failure", "BAD-REQUEST", "`config_id` param not found ")
    #
    #     except Exception as e:
    #         return Utils.sendResponse("failure", "UNKNOWN-FAILURE", e)

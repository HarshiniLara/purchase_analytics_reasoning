import logging
import cherrypy
import pandas as pd

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration import constants
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration.Utils import Utils
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.integration.workdrive_service import \
    WorkDriveService


class WorkDriveController:
    logging.info(f"\n\n----Work-Drive API STARTS ----\n\n")

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST', 'PUT'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def create_community_and_bulk_repeat(self, config_id):
        try:
            logging.info(f"----Create Community and bulk Repeat for config id :: {config_id}")
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = WorkDriveService.publish_create_message(request_data)
            return response
        except Exception as e:
            logging.exception(f"Exception occurred while running community :: {e}")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST', 'PUT'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def update_community(self, config_id):
        try:
            logging.info(f"----update Community for config id :: {config_id}")
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = WorkDriveService.publish_update_message(request_data)
            return response
        except Exception as e:
            logging.exception(f"Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['GET'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def get_community(self, config_id):
        logging.info(f"----get Community for config id :: {config_id}")
        try:
            response = Utils.get_data_from_zos(config_id, constants.COMMUNITY_KEY_NAME)
            if response is None:
                response = Utils.construct_response("failure", "BAD_REQUEST", "INVALID_CONFIG_ID - config_id not found")
                return response
            else:
                logging.info(f"REAS :: WorkDriveService :: get_community_results :: results retrieved from the Zos")
                return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveService :: Exception occurred while running community  \n{e}\n")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def repeat_suggestions(self):
        logging.info(f"----get repeat suggestions")
        try:
            request_data = cherrypy.request.json
            request_data = request_data.get("repeat_input")
            logging.info(f"The Request Data length is :: {len(request_data)}")
            repeat_input_df = pd.DataFrame(request_data)
            response = WorkDriveService.get_repeat_files(repeat_input_df)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['DELETE'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def delete_community(self, config_id):
        logging.info(f"delete graph for config id :: {config_id}")
        try:
            response = WorkDriveService.delete_graph(config_id)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def delete_node(self, config_id):
        logging.info(f"delete node for config id :: {config_id}")
        try:
            request_data = cherrypy.request.json
            request_data['config_id'] = config_id
            response = WorkDriveService.delete_node(request_data)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred while training Repeat ::{e} ")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

    @cherrypy.expose
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def process_file_suggestions(self):
        logging.info(f"---- get_file_suggestions")
        try:
            request_data = cherrypy.request.json
            request_data = [request_data['get_file_suggestions']]
            response = WorkDriveService.get_final_files_suggestion(request_data)
            return response
        except Exception as e:
            logging.exception(f"REAS :: WorkDriveController :: Exception occurred suggesting files ::{e} ")
            cherrypy.response.status = 500
            return Utils.construct_response(constants.FAILURE_STATUS, constants.FAILURE_CODE, e)

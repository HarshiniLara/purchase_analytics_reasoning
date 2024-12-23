import copy
import random
from time import time

import cherrypy
import json
import logging

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.core.nmm_controller import \
    Network_Matchmaking_Controller as Controller
from .utils.nmm_config import NMM_CONFIG
from .utils.nmm_constants import Network_Matchmaking_Constants as CONST
from .utils.nmm_utils import NMM_Utils

from .zos_objects.new_attendees import New_Attendees


class Network_Matchmaking_API:

    # API endpoints

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def bulk_training_api(self):
        """
            Backstage team will be sending the attendee profiles and interactions for several events of the orgs
            as csv.
            The Dataset will be read, preprocessed and stored in ZOS.

        """

        try:
            request_json = cherrypy.request.json
            zg_id = request_json['zg_id']
            event_id = None
            if 'event_id' in request_json:
                event_id = request_json['event_id']
            attendee_profiles_path = request_json['attendee_profiles']['attendee_profiles_path']
            interactions_path = request_json['attendee_interactions']['attendee_interactions_path']
            attendee_id_column = request_json['attendee_profiles']['meta_info']['attendee_id_column']
            sender_column = request_json['attendee_interactions']['meta_info']['sender_column']
            receiver_column = request_json['attendee_interactions']['meta_info']['receiver_column']

            logging.info("{} {} {}".format(zg_id, attendee_profiles_path, interactions_path))
            message = {
                'type': "bulk_training",
                'zg_id': zg_id,
                'event_id': event_id,
                'attendee_profiles_path': attendee_profiles_path,
                'interactions_path': interactions_path,
                'attendee_id_column': attendee_id_column,
                'sender_column': sender_column,
                'receiver_column': receiver_column
            }
            logging.info(f"bulk_training_api : Publishing message to the {CONST.BULK_TRAINING_QUEUE} queue.")
            success = NMM_Utils.publish_message_to_consumer(CONST.BULK_TRAINING_QUEUE, message)
            if success:
                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "Bulk preprocessing and Training has been scheduled properly...",
                    "data": {}
                }
        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def new_attendee_creation_api(self):
        """
            New attendee has signed up and the Backstage server will call this API to store the attendee profile
            in already fetched data

            Usecases:
                1. Org data and Event data already found
                2. Org data found but new Event
                3. New Org

        """

        try:
            request_json = cherrypy.request.json
            zg_id = request_json['zg_id']
            event_id = request_json['event_id']
            attendee_profiles = request_json['attendee_profiles']

            t1 = time()
            timeout = 1000   # in ms
            is_lock_acquired = False
            try:
                is_lock_acquired = NMM_Utils.acquire_lock(key='NMM_NEW_ATTENDEES', timeout=timeout, id_=attendee_profiles[0]['id'])
                logging.info(f'\n\n\n\n is_lock_acquired:::: {is_lock_acquired}')
                if is_lock_acquired:
                    t3 = time()
                    Controller(zg_id).add_to_new_attendees_and_publish_message(event_id, attendee_profiles, consumer_side_storage=False, all_events=True)
                    t4 = time()
                    logging.info(f'\n\n\nTime taken for add_to_new_attendees_object :: {t4 - t3:0.2f} seconds for {attendee_profiles[0]["id"]}')
                else:
                    raise Exception(f"Cannot acquire lock in {timeout} ms.")
            except:
                # publish_this_attendee_alone
                Controller.publish_attendee_creation_message(zg_id, event_id, attendee_profiles)
                logging.info('\n\n\n\n\nException occured. Publishing message directly.')
            finally:
                if is_lock_acquired:
                    logging.info(f'\n\n\nLock released by {attendee_profiles[0]["id"]}')
                    NMM_Utils.release_lock(key='NMM_NEW_ATTENDEES', id_=attendee_profiles[0]['id'])

            # lock.acquire()
            # try:
            #     add_to_new_attendees_object(zg_id, event_id, attendee_profiles)
            # except:
            #     # publish_this_attendee_alone
            #     publish_attendee_creation_message(zg_id, event_id, attendee_profiles)
            #     logging.info('\n\n\n\n\nException occured. Publishing message directly.')
            # finally:
            #     lock.release()

            t2 = time()
            logging.info(f'\n\n\nTime taken total attendee addition :: {t2 - t1:0.2f} seconds for {attendee_profiles[0]["id"]}')
            # Always return Success response
            return {
                "status": "success",
                "code": 200,
                "message": "The details of the attendees have been scheduled for addition into the model.",
                "data": {}
            }
        except Exception as e:
            logging.info(f'Exception occured: {e}')
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def new_interaction_api(self):
        """
            Attendees interact with each other. Those interactions are captured for training.

            Usecases:
                1. Sender requests Receiver for an interaction.
                2. Receiver accepts the request.
                3. Receiver rejects the request.
                4. Sender cancels the request.
        """

        try:
            request_json = cherrypy.request.json
            zg_id = request_json['zg_id']
            event_id = request_json['event_id']
            interactions = request_json['interactions']
            message = {
                'type': 'new_interaction',
                'zg_id': zg_id,
                'event_id': event_id,
                'interactions': interactions
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:
                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "The interactions of the attendees have been scheduled for addition into the model for updating the preferences of the attendees.",
                    "data": {}
                }
        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }


    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def add_user_preferences_api(self):
        """
            Adding explicit preferences of the user.
        """

        try:
            request_json = cherrypy.request.json
            zg_id = request_json['zg_id']
            attendee_id = request_json['attendee_id']
            preferences = request_json['preferences']
            message = {
                'type': 'add_user_preferences',
                'zg_id': zg_id,
                'attendee_id': attendee_id,
                'preferences': preferences
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:
                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "The preferences of the attendees have been scheduled for model augmentation.",
                    "data": {}
                }
        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }


    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def get_attendee_recommendations_api(self):
        """
            Attendee uses the Events app and looking for someone to interact in Networking section in an Event.

            Usecases:
                1. Trained Attendee with latest interactions modelled - No fine-tuning
                2. Trained Attendee without latest interactions modelled - quick fine-tuning
                3. Untrained Attendee - quick fine-tuning

            Steps:
                1. Check for latest triplet entries
                2. If pending transactions, Do quick fine-tuning
                3. Predict with the updated model
        """
        try:
            req_start_time = time()
            request_json = cherrypy.request.json
            zg_id = request_json['zg_id']
            event_id = request_json['event_id']
            attendee_id = request_json['attendee_id']
            favorite_attendee_id = request_json.get('favorite_attendee_id', None)
            preferences = request_json.get("preferences", None)
            domain = request_json.get("domain", None)
            top_N = request_json.get("top_n", NMM_CONFIG.TOP_K)
            if top_N <= 0: top_N = NMM_CONFIG.TOP_K

            logging.info(f"\n\n\n{domain}\n\n\n")
            if zg_id:

                if favorite_attendee_id:
                    attendees_similar_to_favorite_attendee, untrained_attendees_similar_to_favorite_attendee = Controller(
                        zg_id).recommend_similar_to_favourite(event_id, attendee_id, favorite_attendee_id, domain)
                    attendees_similar_to_favorite_attendee = NMM_Utils.insert_random_positions(
                        attendees_similar_to_favorite_attendee[:top_N],
                        untrained_attendees_similar_to_favorite_attendee[:top_N])
                    logging.info(
                        f'\n\n\n\nNMM get_attendee_recommendations_api::::::::::: attendees_similar_to_favorite_attendee: {attendees_similar_to_favorite_attendee}')
                    # result = json.dumps({'attendees_similar_to_favorite_attendee': attendees_similar_to_favorite_attendee[:top_N]})
                    recommendation_result = {
                        'attendees_similar_to_favorite_attendee': attendees_similar_to_favorite_attendee[:top_N]
                    }
                elif preferences:
                    if domain == "resume_search":
                        top_N = 1000
                        attendees_with_matching_preferences_strict_filter, attendees_with_matching_preferences_category_A, attendees_with_matching_preferences_category_B = Controller(
                            zg_id).filter_based_on_preferences(event_id, preferences)
                        attendees_with_matching_preferences_categorized = [item for item in
                                                                           attendees_with_matching_preferences_category_A
                                                                           if
                                                                           item not in attendees_with_matching_preferences_strict_filter]
                        attendees_with_matching_preferences_categorized = attendees_with_matching_preferences_categorized[
                                                                          :top_N]
                    else:
                        attendees_with_matching_preferences_strict_filter, attendees_with_matching_preferences_category_A, attendees_with_matching_preferences_category_B = Controller(
                            zg_id).recommend_based_on_preferences(event_id, attendee_id, preferences, domain)

                        attendees_with_matching_preferences_strict_filter += [item for item in
                                                                              attendees_with_matching_preferences_category_A
                                                                              if
                                                                              item not in attendees_with_matching_preferences_strict_filter]
                        attendees_with_matching_preferences_strict_filter = attendees_with_matching_preferences_strict_filter[
                                                                            :top_N]

                        attendees_with_matching_preferences_categorized = attendees_with_matching_preferences_strict_filter[
                                                                          top_N:]
                        attendees_with_matching_preferences_categorized += [item for item in
                                                                            attendees_with_matching_preferences_category_B
                                                                            if
                                                                            item not in attendees_with_matching_preferences_strict_filter]
                        attendees_with_matching_preferences_categorized = attendees_with_matching_preferences_categorized[
                                                                          :top_N]

                    # for item in attendees_with_matching_preferences_category_A + attendees_with_matching_preferences_category_B:
                    #     if item not in attendees_with_matching_preferences_categorized and item not in attendees_with_matching_preferences_strict_filter:
                    #         attendees_with_matching_preferences_categorized.append(item)
                    # attendees_with_matching_preferences.extend([item for item in attendees_with_matching_category_preferences if item not in attendees_with_matching_preferences])

                    logging.info(
                        f'\n\n\n\nNMM get_attendee_recommendations_api::::::::::: attendees_with_matching_preferences: {attendees_with_matching_preferences_strict_filter}')
                    logging.info(
                        f'\n\n\n\nNMM get_attendee_recommendations_api::::::::::: attendees_with_matching_preferences_other_similar: {attendees_with_matching_preferences_categorized}')

                    recommendation_result = {
                        'filtered_attendees': attendees_with_matching_preferences_strict_filter[:top_N],
                        'other_similar_attendees': attendees_with_matching_preferences_categorized[:top_N]
                    }
                else:
                    # combine three recommendations here into one
                    recommendation = Controller(zg_id).get_recommendation_results_for_api(event_id, attendee_id, Required_TOP_K=top_N, domain=domain)
                    # recommendation = Controller(zg_id).recommend(event_id, key, domain=domain)

                    logging.info(f'\n\n\n\nNMM get_attendee_recommendations_api::::::::::: attendees_like_him: {recommendation["attendees_like_him"]}')
                    logging.info(f'\n\nNMM get_attendee_recommendations_api::::::::::: attendees_with_similar_taste: {recommendation["attendees_with_similar_taste"]}')
                    logging.info(f'\n\nNMM get_attendee_recommendations_api::::::::::: attendees_similar_to_matched_interactions: {recommendation["attendees_similar_to_matched_interactions"]}')
                    logging.info(f'\n\nNMM get_attendee_recommendations_api::::::::::: attendees_similar_to_interactions: {recommendation["attendees_similar_to_interactions"]}')
                    logging.info(f'\n\nNMM get_attendee_recommendations_api::::::::::: combined_recommendations: {recommendation["combined_recommendations"]}')
                    # logging.info(f'\n\nNMM get_attendee_recommendations_api::::::::::: recommendation reasoning: {recommendation["reasoning"]}\n\n\n\n')

                    recommendation_result = recommendation

                    live_event_current_status = NMM_Utils.get_live_event_redis_key(key=f'{CONST.REDIS_LIVE_EVENT}_{zg_id}_{event_id}')

                    NMM_Utils.set_live_event_redis_key(key=f'{CONST.REDIS_LIVE_EVENT}_{zg_id}_{event_id}', expiry=NMM_CONFIG.LIVE_EVENT_EXPIRY)

                    cold_start_user = recommendation["attendees_like_him"] and recommendation["attendees_like_him"][0]['score'] == '0'
                    is_event_going_live_for_first_time = live_event_current_status == 0
                    logging.info(f'\n\n\n\nNetworkMatchmaking API:::: cold_start_user::: {cold_start_user}')
                    logging.info(f'\n\n\n\nNetworkMatchmaking API:::: is_event_going_live_for_first_time::: {is_event_going_live_for_first_time}')
                    if cold_start_user or is_event_going_live_for_first_time:
                        message = {
                            'type': 'live_event_notification',
                            'zg_id': zg_id,
                            'event_id': event_id,
                            'attendee_id': attendee_id
                        }
                        logging.info(f'\n\n\n\n\n Publishing live_event_notification for zgid {zg_id} and event_id {event_id}')
                        NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)

                req_end_time = time()
                response_time = f"{req_end_time - req_start_time:0.2f} s"
                logging.info(f"\n\nNMM ::: API time taken ::: Prediction : {response_time}")

                return {
                    "status": "success",
                    "code": 200,
                    "message": "Matchmaking has been successfully completed for the attendee.",
                    "data": recommendation_result,
                    "response_time": response_time
                }
            else:
                raise Exception("ZGID is None")
        except Exception as e:
            logging.exception(f"NMM Exception : {e}")
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def preference_deletion_api(self):
        try:
            request_json = cherrypy.request.json

            zg_id = request_json['zg_id']
            attendee_id = request_json['attendee_id']
            delete_all_preferences = request_json['delete_all_preferences']
            preferences = request_json.get('preferences')

            if delete_all_preferences is False and (preferences is None or len(preferences) == 0):
                return {
                    "status": "error",
                    "code": 400,
                    "message": "Preferences should be provided for deletion.",
                    "data": {}
                }

            message = {
                'type': 'preference_deletion',
                'zg_id': zg_id,
                'attendee_id': attendee_id,
                'delete_all_preferences': delete_all_preferences,
                'preferences': preferences
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:
                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "Preference deletion task have been scheduled for model augmentation.",
                    "data": {}
                }
        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def attendee_deletion_api(self):
        try:
            request_json = cherrypy.request.json
            message = {
                'type': 'attendees_deletion',
                'zg_id': request_json["zg_id"],
                'event_id': request_json.get('event_id', None),
                'attendees': request_json["attendees"]
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:
                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "Attendee deletion task have been scheduled for model augmentation.",
                    "data": {}
                }

        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def event_deletion_api(self):
        try:
            request_json = cherrypy.request.json
            message = {
                'type': 'event_deletion',
                'zg_id': request_json["zg_id"],
                'event_id': request_json["event_id"]
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:

                new_attendees = NMM_Utils.get_new_attendees_object()
                new_attendees_consumer = NMM_Utils.get_new_attendees_object(consumer=True)
                # live_events = NMM_Utils.get_live_events_object()

                zg_id = request_json['zg_id']
                event_id = request_json['event_id']
                if zg_id in new_attendees.keys() and event_id in new_attendees[zg_id].keys():
                    del new_attendees[zg_id][event_id]
                if zg_id in new_attendees_consumer.keys() and event_id in new_attendees_consumer[zg_id].keys():
                    del new_attendees_consumer[zg_id][event_id]

                # if zg_id in live_events.keys() and event_id in live_events[zg_id].keys():
                #     del live_events[zg_id][event_id]

                NMM_Utils.save_new_attendees_object(new_attendees)
                NMM_Utils.save_new_attendees_object(new_attendees, consumer=True)
                # NMM_Utils.save_live_events_object(live_events)

                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "Event deletion task have been scheduled for model augmentation.",
                    "data": {}
                }

        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }

    @cherrypy.expose()
    @cherrypy.tools.allow(methods=['POST'])
    @cherrypy.tools.json_in()
    @cherrypy.tools.json_out()
    def org_deletion_api(self):
        try:
            request_json = cherrypy.request.json
            message = {
                'type': 'org_deletion',
                'zg_id': request_json["zg_id"],
            }
            success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if success:
                # deleting the new_attendees object.
                new_attendees = NMM_Utils.get_new_attendees_object()
                new_attendees_consumer = NMM_Utils.get_new_attendees_object(consumer=True)
                # live_events = NMM_Utils.get_live_events_object()

                zg_id = request_json['zg_id']
                if zg_id in new_attendees.keys():
                    del new_attendees[zg_id]
                if zg_id in new_attendees_consumer.keys():
                    del new_attendees_consumer[zg_id]
                # if zg_id in live_events.keys():
                #     del live_events[zg_id]

                NMM_Utils.save_new_attendees_object(new_attendees)
                NMM_Utils.save_new_attendees_object(new_attendees, consumer=True)
                # NMM_Utils.save_live_events_object(live_events)

                # Success response
                return {
                    "status": "success",
                    "code": 200,
                    "message": "Org deletion task have been scheduled for model augmentation.",
                    "data": {}
                }
        except:
            pass

        # Error response
        return {
            "status": "error",
            "code": 500,
            "message": "Internal Server Error: An unexpected error occurred while processing the request. Please contact the developer.",
            "data": {}
        }


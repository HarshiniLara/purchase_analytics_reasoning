import ast
import json
import logging
import urllib.parse
from time import time

from resources.rabbitmq.consumer_handler import RabbitMQConsumerHandler

from ..core.nmm_controller import Network_Matchmaking_Controller as Controller
from ..utils.nmm_utils import NMM_Utils
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from ..zos_objects.new_attendees import New_Attendees


class Retrain_Consumer(RabbitMQConsumerHandler):

    def consume(self, message):
        logging.info(f"NMM::::::::: message: {message} type: {type(message)}")
        message = json.loads(message)
        zg_id = message['zg_id']
        if message['type'] == 'new_user':
            event_id = message['event_id']
            attendee_profiles = message['attendee_profiles']

            Controller(zg_id).add_to_new_attendees_and_publish_message(event_id, attendee_profiles, consumer_side_storage=True, all_events=True)

            # Controller(zg_id).new_user_creation(attendee_profiles, event_id)
        elif message['type'] == 'new_interaction':
            event_id = message['event_id']
            interactions = message['interactions']
            Controller(zg_id).new_interaction_creation(interactions, event_id)
        elif message['type'] == 'add_user_preferences':
            attendee_id = message['attendee_id']
            preferences = message['preferences']
            Controller(zg_id).add_user_preferences(attendee_id, preferences)
        elif message['type'] == 'retrain':
            event_id = message.get('event_id', None)
            # Controller(zg_id).train_model(retraining=True, event_id=event_id)
        elif message['type'] == 'preference_deletion':
            attendee_id = message['attendee_id']
            delete_all_preferences = message['delete_all_preferences']
            preferences = message['preferences']
            Controller(zg_id).delete_user_preferences(attendee_id, delete_all_preferences, preferences)
        elif message['type'] == 'attendees_deletion':
            event_id = message.get('event_id', None)
            Controller(zg_id).delete_attendees(message['attendees'], event_id)
        elif message['type'] == 'event_deletion': Controller(zg_id).delete_event(message['event_id'])
        elif message['type'] == 'org_deletion': Controller(zg_id).delete_org()
        elif message['type'] == 'live_event_notification':
            event_id = message['event_id']
            attendee_id = message['attendee_id']

            #### publish live_event_notification in the api side.
            Controller(zg_id).add_to_new_attendees_and_publish_message(event_id, [], consumer_side_storage=False, all_events=False, attendee_id=attendee_id)
            #### publish live_event_notification in the consumer side.
            Controller(zg_id).add_to_new_attendees_and_publish_message(event_id, [], consumer_side_storage=True, all_events=False, attendee_id=attendee_id)


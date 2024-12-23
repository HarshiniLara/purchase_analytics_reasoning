import logging
from time import time

from resources.handlers.zos.zosmanager import ZosManager

from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST

from resources.handlers.redis.redis_cache_util import RedisCacheUtil

from ..utils.nmm_config import NMM_CONFIG
from ..utils.nmm_utils import NMM_Utils


class New_Attendees:

    @staticmethod
    def initialize_new_attendees_object(zg_id, event_id, consumer=False):
        new_attendees = NMM_Utils.get_new_attendees_object(consumer=consumer)
        if zg_id not in new_attendees:
            new_attendees[zg_id] = {}
        if event_id not in new_attendees[zg_id]:
            new_attendees[zg_id][event_id] = {}
        if not new_attendees[zg_id][event_id]:
            new_attendees[zg_id][event_id] = {'last_entered_time': time(),
                                              'profiles_info': []}
        return new_attendees

    @staticmethod
    def is_conditions_satisfied(new_attendees, zg_id, event_id, consumer_side_storage):
        logging.info(f'\n\n\nChecking conditions for {zg_id}, {event_id}')
        last_entered_time = new_attendees[zg_id][event_id]['last_entered_time']
        profiles_info = new_attendees[zg_id][event_id]['profiles_info']

        is_event_live = False
        value = NMM_Utils.get_live_event_redis_key(key=f'{CONST.REDIS_LIVE_EVENT}_{zg_id}_{event_id}')
        if value:
            is_event_live = True

        count_threshold = NMM_CONFIG.NEW_ATTENDEES_COUNT_THRESHOLD
        time_threshold = NMM_CONFIG.NEW_ATTENDEES_TIME_THRESHOLD
        if is_event_live:
            count_threshold = NMM_CONFIG.NEW_ATTENDEES_COUNT_THRESHOLD_LIVE
            time_threshold = NMM_CONFIG.NEW_ATTENDEES_TIME_THRESHOLD_LIVE

        time_exceeded = False
        current_time = time()
        if (len(profiles_info) > 0) and (consumer_side_storage or ((current_time - last_entered_time) >= time_threshold)):
            time_exceeded = True
        count_exceeded = False
        if len(profiles_info) >= count_threshold:
            count_exceeded = True

        logging.info(f'\n\nTime exceeded: {time_exceeded}')
        logging.info(f'\n\ncount exceeded: {count_exceeded}')
        logging.info(f'\n\nis_event_live: {is_event_live}')
        return time_exceeded or count_exceeded

    @staticmethod
    def clear_empty_data_events(new_attendees):
        for zg_id in new_attendees.keys():
            empty_events = []
            for event_id in new_attendees[zg_id].keys():
                if len(new_attendees[zg_id][event_id]['profiles_info']) == 0:
                    empty_events.append(event_id)
            for empty_event in empty_events:
                del new_attendees[zg_id][empty_event]

import logging
from time import time

from resources.handlers.zos.zosmanager import ZosManager

from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST

from ..utils.nmm_config import NMM_CONFIG
from ..utils.nmm_utils import NMM_Utils


class LiveEvents:
    @staticmethod
    def initialize_live_events_object(zg_id, event_id):
        live_events = NMM_Utils.get_live_events_object()
        if zg_id not in live_events:
            live_events[zg_id] = {}
        if event_id not in live_events[zg_id]:
            live_events[zg_id][event_id] = {}
        if not live_events[zg_id][event_id]:
            live_events[zg_id][event_id] = {'last_recommended_time': time()}
        return live_events

    @staticmethod
    def remove_past_events(live_events, new_attendees):
        current_time = time()

        for zg_id in live_events.keys():
            past_events = []
            for event_id in live_events[zg_id].keys():
                last_recommended_time = live_events[zg_id][event_id]['last_recommended_time']
                if (current_time - last_recommended_time) > NMM_CONFIG.PAST_EVENTS_THRESHOLD:
                    past_events.append(event_id)
            logging.info(f'\n\n\nPast events:::: {past_events}')
            for past_event in past_events:
                del live_events[zg_id][past_event]
                if zg_id in new_attendees.keys() and past_event in new_attendees[zg_id]:
                    del new_attendees[zg_id][past_event]

        return live_events, new_attendees

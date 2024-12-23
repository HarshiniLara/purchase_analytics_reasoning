import logging
import pickle

import pandas as pd
from ast import literal_eval
import os

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.zos_objects.atomic_files import \
    Atomic_Files
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
LABEL = CONST.LABEL


class Interactions_Preprocessor:

    def __init__(self, zg_id):
        self.zg_id = zg_id
        self.sender = 'sender'
        self.receiver = 'receiver'

    def __load_atomic_files(self):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zg_id)
        if atomic_files is None:
            atomic_files = Atomic_Files(self.zg_id)
        self.atomic_files = atomic_files

    def update_interactions(self, new_interactions: list, event_id=None):

        # methods for updating data in the user_profiles.
        def update_user_profiles_matched_interactions(sender, receiver):
            existing_matched_interactions_sender = self.atomic_files.user_profiles.loc[self.atomic_files.user_profiles['id'] == sender, 'matched_interactions'].iloc[0].copy()
            existing_matched_interactions_receiver = self.atomic_files.user_profiles.loc[self.atomic_files.user_profiles['id'] == receiver, 'matched_interactions'].iloc[0].copy()
            if receiver not in existing_matched_interactions_sender:
                existing_matched_interactions_sender.append(receiver)
            if sender not in existing_matched_interactions_receiver:
                existing_matched_interactions_receiver.append(sender)
            self.atomic_files.user_profiles.at[self.atomic_files.user_profiles[self.atomic_files.user_profiles['id'] == sender].index[0], 'matched_interactions'] = existing_matched_interactions_sender
            self.atomic_files.user_profiles.at[self.atomic_files.user_profiles[self.atomic_files.user_profiles['id'] == receiver].index[0], 'matched_interactions'] = existing_matched_interactions_receiver

        def update_user_profiles_interactions(sender, receiver):
            existing_interactions = self.atomic_files.user_profiles.loc[self.atomic_files.user_profiles['id'] == sender, 'interactions'].iloc[0].copy()
            if receiver not in existing_interactions:
                existing_interactions.append(receiver)
            self.atomic_files.user_profiles.at[self.atomic_files.user_profiles[self.atomic_files.user_profiles['id'] == sender].index[0], 'interactions'] = existing_interactions

        def update_event_ids(user_id):
            existing_events = self.atomic_files.user_profiles.loc[self.atomic_files.user_profiles['id'] == user_id, 'event_ids'].iloc[0].copy()
            if event_id not in existing_events:
                existing_events.append(event_id)
            self.atomic_files.user_profiles.at[self.atomic_files.user_profiles[self.atomic_files.user_profiles['id'] == user_id].index[0], 'event_ids'] = existing_events
            logging.info(f'NMM Preprocessor::::::::::::::::  events attended by user {user_id}: {existing_events}')

        def update_is_interactions_trained_column(user_id):
            self.atomic_files.user_profiles.loc[self.atomic_files.user_profiles['id'] == user_id, 'is_interactions_trained'] = False

        self.__load_atomic_files()
        lookup_table = self.atomic_files.lookup_table
        reversed_lookup = {v: k for k, v in lookup_table.items()}
        interactions = self.atomic_files.get_triplets(LABEL.INTERACTION)
        matched_interactions = self.atomic_files.get_triplets(LABEL.MATCH)

        logging.info(f'\n\n\n\nInteractions Preprocessor::::::::::::::::::')
        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::::No. of existing interactions : {len(interactions.explode("receiver"))}')
        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::::No. of existing matched interactions : {len(matched_interactions.explode("receiver"))}')

        for interaction in new_interactions:
            new_sender = str(interaction['sender_id'])
            new_receiver = str(interaction['receiver_id'])
            # logging.info(f'\n\nnew sender: {new_sender}, new receiver: {new_receiver}')
            if new_sender == new_receiver:
                logging.info(f'ignoring {interaction}')
                continue
            if new_sender not in self.atomic_files.user_profiles['id'].values:
                logging.info(f'{new_sender} id not present')
                continue
            if new_receiver not in self.atomic_files.user_profiles['id'].values:
                logging.info(f'{new_receiver} id not present')
                continue
            if new_sender + '_a' not in reversed_lookup.keys() or new_receiver + '_a' not in reversed_lookup.keys():
                continue
            new_sender_a = reversed_lookup[new_sender + '_a']
            new_sender_p = reversed_lookup[new_sender + '_p']
            new_receiver_a = reversed_lookup[new_receiver + '_a']
            new_receiver_p = reversed_lookup[new_receiver + '_p']

            # If new_sender_a in interactions_df
            if new_sender_a in interactions['sender'].values:
                # Append new_receiver_p to interactions_df
                interactions.loc[interactions['sender'] == new_sender_a, 'receiver'].iloc[0].append(new_receiver_p)
            else:
                # Add a new row to interactions_df
                interactions = pd.concat([interactions, pd.Series({'sender': new_sender_a, 'receiver': [new_receiver_p], 'is_trained': False}).to_frame().T], ignore_index=True)

            # update interactions column for a new sender interaction in the user profiles.
            update_user_profiles_interactions(new_sender, new_receiver)
            # set is_trained = False in the user profiles for a new interaction of sender and receiver.
            update_is_interactions_trained_column(new_sender)
            update_is_interactions_trained_column(new_receiver)
            interactions.loc[interactions['sender'] == new_sender_a, 'is_trained'] = False
            if event_id:
                update_event_ids(new_sender)
                update_event_ids(new_receiver)

            # If new_receiver_a actively interacted with sender before
            if new_receiver_a in interactions['sender'].values and new_sender_p in interactions[interactions['sender'] == new_receiver_a]['receiver'].iloc[0]:
                # Append new_sender_p to matched_interactions_df
                if new_sender_a in matched_interactions['sender'].values:
                    existing_matched_interactions = matched_interactions.loc[matched_interactions['sender'] == new_sender_a, 'receiver'].iloc[0]
                    if new_receiver_p not in existing_matched_interactions:
                        existing_matched_interactions.append(new_receiver_p)
                else:
                    matched_interactions = pd.concat([matched_interactions, pd.Series({'sender': new_sender_a, 'receiver': [new_receiver_p]}).to_frame().T], ignore_index=True)
                if new_receiver_a in matched_interactions['sender'].values:
                    existing_matched_interactions = matched_interactions.loc[matched_interactions['sender'] == new_receiver_a, 'receiver'].iloc[0]
                    if new_sender_p not in existing_matched_interactions:
                        existing_matched_interactions.append(new_sender_p)
                else:
                    matched_interactions = pd.concat([matched_interactions, pd.Series({'sender': new_receiver_a, 'receiver': [new_sender_p]}).to_frame().T], ignore_index=True)
                update_user_profiles_matched_interactions(new_sender, new_receiver)

        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::: No of total interactions {len(interactions.explode("receiver"))}')
        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::: No of total matched interactions {len(matched_interactions.explode("receiver"))}')
        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::: interactions \n{interactions}')
        logging.info(f'\n\nInteractions Preprocessor:::::::::::::::: matched interactions \n{matched_interactions}')

        self.atomic_files.set_triplets(LABEL.INTERACTION, interactions)
        self.atomic_files.set_triplets(LABEL.MATCH, matched_interactions)
        return self.atomic_files

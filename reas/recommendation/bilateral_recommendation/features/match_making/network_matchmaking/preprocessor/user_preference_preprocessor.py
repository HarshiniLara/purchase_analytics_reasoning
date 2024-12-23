import hashlib
import logging
from time import time

import pandas as pd

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.utils.nmm_utils import \
    NMM_Utils
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.zos_objects.atomic_files import \
    Atomic_Files
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
    import Triplet_Labels as LABEL


class UserPreferencePreprocessor:

    def __init__(self, zg_id, user_prefers_relation_id=1):
        self.zg_id = zg_id
        self.user_prefers_relation_id = user_prefers_relation_id

    def __load_atomic_files(self):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zg_id)
        if atomic_files is None:
            atomic_files = Atomic_Files(self.zg_id)
        self.atomic_files = atomic_files

    def __get_hash(self, column_name, value):
        col_name_hash = hashlib.md5(str(column_name).encode()).hexdigest()
        value_hash = hashlib.md5(str(value).encode()).hexdigest()
        actual_value = f'{col_name_hash[:5]}-{value_hash[:5]}'
        return actual_value

    def __load_essentials(self):
        lookup_table = self.atomic_files.lookup_table
        entity_table = self.atomic_files.entity_table
        entity_embeddings = self.atomic_files.entity_embeddings
        existing_explicit_preferences = self.atomic_files.get_triplets(LABEL.Preference)
        reverse_lookup_table = {v: k for k, v in lookup_table.items()}
        return lookup_table, entity_table, entity_embeddings, existing_explicit_preferences, reverse_lookup_table

    def update_user_preferences(self, attendee_id: str, preferences: list):
        t1 = time()
        self.__load_atomic_files()
        lookup_table, entity_table, entity_embeddings, existing_explicit_preferences, reverse_lookup_table = self.__load_essentials()

        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: Existing explicit preferences::: {len(existing_explicit_preferences)} \n{existing_explicit_preferences}')

        # get the lookup id of attendee.
        attendee_lookup_id_a = reverse_lookup_table[attendee_id + '_a']
        attendee_lookup_id_p = reverse_lookup_table[attendee_id + '_p']

        # get the hash id of the preference. if not exists create new.
        # Then get the lookup_id for the preference.
        # create kg with user_lookup_id_a prefers lookup_id_entity
        kg_entities = []
        for preference in preferences:
            column_name = preference['column_name']
            value = preference['value']
            hashed_value = self.__get_hash(column_name, value)
            if hashed_value in entity_table:
                entity_lookup_id = reverse_lookup_table[hashed_value]
            else:
                entity_table[hashed_value] = value
                entity_embeddings[hashed_value] = NMM_Utils.prepare_entity_embeddings(value)
                key = list(lookup_table.keys())[-1] + 1
                lookup_table[key] = hashed_value
                entity_lookup_id = key
            kg_entities.append(entity_lookup_id)
        active_explicit_preferences = pd.DataFrame({'h': [attendee_lookup_id_a] * len(kg_entities), 'r': [self.user_prefers_relation_id] * len(kg_entities), 't': kg_entities})
        passive_explicit_preferences = pd.DataFrame({'h': [attendee_lookup_id_p] * len(kg_entities), 'r': [self.user_prefers_relation_id] * len(kg_entities), 't': kg_entities})
        explicit_preferences = pd.concat([active_explicit_preferences, passive_explicit_preferences])
        explicit_preferences['is_trained'] = False
        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: new explicit preferences::: {len(explicit_preferences)}\n{explicit_preferences}')

        existing_explicit_preferences = pd.concat([existing_explicit_preferences, explicit_preferences])
        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: all explicit preferences after addition::: {len(existing_explicit_preferences)}\n{existing_explicit_preferences}')
        self.atomic_files.set_triplets(LABEL.Preference, existing_explicit_preferences)
        t2 = time()
        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::: time taken for adding explicit preferences:: {t2 - t1:0.2f} s')
        return self.atomic_files, explicit_preferences.shape[0]

    def delete_user_preferences(self, attendee_id: str, delete_all_preferences: bool, preferences: list):
        t1 = time()
        self.__load_atomic_files()
        lookup_table, entity_table, entity_embeddings, existing_explicit_preferences, reverse_lookup_table = self.__load_essentials()

        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: Existing explicit preferences::: {len(existing_explicit_preferences)} \n{existing_explicit_preferences}')

        # get the lookup id of attendee.
        attendee_lookup_id_a = reverse_lookup_table[attendee_id + '_a']
        attendee_lookup_id_p = reverse_lookup_table[attendee_id + '_p']

        if delete_all_preferences:
            # filtered_preferences = existing_explicit_preferences[~existing_explicit_preferences['h'].isin([attendee_lookup_id_a, attendee_lookup_id_p])]
            preferences_to_be_deleted = existing_explicit_preferences[existing_explicit_preferences['h'].isin([attendee_lookup_id_a, attendee_lookup_id_p])][['h', 'r', 't']]
        else:
            # get the hash id of the preference. if not exists skip
            entities_to_be_deleted = []
            for preference in preferences:
                column_name = preference['column_name']
                value = preference['value']
                hashed_value = self.__get_hash(column_name, value)
                if hashed_value in entity_table:
                    entity_lookup_id = reverse_lookup_table[hashed_value]
                    entities_to_be_deleted.append(entity_lookup_id)
            active_preferences_to_be_deleted = pd.DataFrame({'h': [attendee_lookup_id_a] * len(entities_to_be_deleted), 'r': [self.user_prefers_relation_id] * len(entities_to_be_deleted), 't': entities_to_be_deleted})
            passive_preferences_to_be_deleted = pd.DataFrame({'h': [attendee_lookup_id_p] * len(entities_to_be_deleted), 'r': [self.user_prefers_relation_id] * len(entities_to_be_deleted), 't': entities_to_be_deleted})
            preferences_to_be_deleted = pd.concat([active_preferences_to_be_deleted, passive_preferences_to_be_deleted])

        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: preference triplets to be deleted:::  {len(preferences_to_be_deleted)}\n{preferences_to_be_deleted}')
        # Merge the DataFrames to find the common rows
        merged_df = pd.merge(existing_explicit_preferences, preferences_to_be_deleted, on=['h', 'r', 't'])
        # Remove the common rows from the existing preferences.
        filtered_preferences = existing_explicit_preferences[~existing_explicit_preferences.isin(merged_df.to_dict('list')).all(axis=1)]

        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::::::::: preference triplets after deletion:::  {len(filtered_preferences)}\n{filtered_preferences}')
        self.atomic_files.set_triplets(LABEL.Preference, filtered_preferences)
        t2 = time()
        logging.info(f'\n\n\nNMM UserPreferencePreprocessor:::: time taken for deleting explicit preferences:: {t2 - t1:0.2f} s')
        return self.atomic_files, preferences_to_be_deleted.shape[0]

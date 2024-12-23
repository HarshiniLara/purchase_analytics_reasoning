import logging

import pandas as pd
import numpy as np
import torch
from sklearn.decomposition import PCA

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
    import Triplet_Labels as LABEL
from .nmm_zos_object import ZOS_Object
from .event_catalog import Event_Catalog
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from ..utils.nmm_utils import NMM_Utils
from ..utils.nmm_config import NMM_CONFIG


class Atomic_Files(ZOS_Object):

    key_idfr = CONST.ZOS_ATOMIC_FILES


    def __init__(self, zgid):
        super().__init__(zgid)

        self.user_profiles_default_columns = CONST.UPROF_COLS.default_user_profile_columns
        self.user_profiles: pd.DataFrame = pd.DataFrame(columns=self.user_profiles_default_columns)
        self.no_of_batches = 1
        self.lookup_table: dict = {}  # {lookup_id : hash}
        self.entity_table: dict = {}  # {hash : entity_value}
        self.relations_table: dict = {}
        self.list_columns = []
        self.list_columns_with_categories = []
        self.entities_categories_maps = {}
        self.entity_embeddings: dict = {}  # {hash : entity_embedding}
        self.entities_numeric_bins = {}
        self.dropped_columns = []
        self.event_catalogs = set()
        self.__triplets = {
            LABEL.Entity_to_Entity: pd.DataFrame(columns=['h', 'r', 't', 'is_trained']),
            LABEL.User_to_Entity: pd.DataFrame(columns=['h', 'r', 't', 'is_trained']),
            LABEL.CF_Train: {
                LABEL.INTERACTION: pd.DataFrame(columns=['sender', 'receiver', 'is_trained']),
                LABEL.MATCH: pd.DataFrame(columns=['sender', 'receiver']),
            },
            LABEL.Preference: pd.DataFrame(columns=['h', 'r', 't', 'is_trained'])
        }


    def initialize_defaults(self):
        default_values = {
            'user_profiles_default_columns': CONST.UPROF_COLS.default_user_profile_columns,
            'user_profiles': pd.DataFrame(columns=self.user_profiles_default_columns),
            'no_of_batches': 1,
            'lookup_table': {},
            'entity_table': {},
            'relations_table': {},
            'list_columns': [],
            'list_columns_with_categories': [],
            'entities_categories_maps': {},
            'entity_embeddings': {},
            'entities_numeric_bins': {},
            'dropped_columns': [],
            'event_catalogs': set(),
            '__triplets': {
                LABEL.Entity_to_Entity: pd.DataFrame(columns=['h', 'r', 't', 'is_trained']),
                LABEL.User_to_Entity: pd.DataFrame(columns=['h', 'r', 't', 'is_trained']),
                LABEL.CF_Train: {
                    LABEL.INTERACTION: pd.DataFrame(columns=['sender', 'receiver', 'is_trained']),
                    LABEL.MATCH: pd.DataFrame(columns=['sender', 'receiver']),
                },
                LABEL.Preference: pd.DataFrame(columns=['h', 'r', 't', 'is_trained'])
            }
        }

        for attr_name, default_value in default_values.items():
            if not hasattr(self, attr_name):
                setattr(self, attr_name, default_value)


    def __copy_embedding(self, lookup_id:int, models:tuple, is_user:bool=False):
        old_model, updated_model = models

        # logging.info(f"\n\n\nCopying Embeddings for lookupid : {lookup_id}")

        node_idx_old = old_model.lookup_id_to_entity_user_index_mappings.get(lookup_id, None) if old_model else None
        node_idx_updated = updated_model.lookup_id_to_entity_user_index_mappings.get(lookup_id, None) if updated_model else None
        old_embeddings = old_model.entity_embed.weight.data if old_model else None
        updated_embeddings = updated_model.entity_embed.weight.data if updated_model else None

        if is_user:
            # logging.info("User")
            node_idx_old = node_idx_old - old_model.n_entities if node_idx_old else None
            node_idx_updated = node_idx_updated - updated_model.n_entities if node_idx_updated else None
            old_embeddings = old_model.user_embed.weight.data if old_model else None
            updated_embeddings = updated_model.user_embed.weight.data if updated_model else None

        if node_idx_old is not None and node_idx_updated is not None:
            embedding_1 = old_embeddings[node_idx_old]
            embedding_2 = updated_embeddings[node_idx_updated]
            embedding = (embedding_1 + embedding_2) / 2
            # logging.info(f'\nAggregating : {node_idx_old}\t{node_idx_updated}')
        elif node_idx_old is not None:
            embedding = old_embeddings[node_idx_old]
            # logging.info(f'\nCopying old model : {node_idx_old}')
        elif node_idx_updated is not None:
            embedding = updated_embeddings[node_idx_updated]
            # logging.info(f'\nCopying updated model : {node_idx_updated}')
        else:
            embedding = NMM_Utils.random_embedding(NMM_CONFIG.EMBED_DIM)
            # logging.info("\nNew lookup id. So initiating random embedding")

        return embedding


    def __get_user_pretrained_embedding(self, user_lookup_id):
        pass


    def __adjust_embedding_dimensions(self, embeddings, target_dimensions):
        if target_dimensions < embeddings.shape[1]:
            # Apply PCA to reduce dimensions
            pca = PCA(n_components=target_dimensions)
            adjusted_embeddings = pca.fit_transform(np.array(embeddings))
        else:
            # Zero-padding to increase dimensions
            adjusted_embeddings = np.pad(embeddings, ((0, 0), (0, target_dimensions - embeddings.shape[1])),
                                         mode='constant')

        return adjusted_embeddings


    def get_pretrained_embeddings(self, nodes: tuple, models: tuple):
        entities, users = nodes
        entities_pretrained_embeddings = None
        user_pretrained_embeddings = None
        if entities:
            entities_pretrained_embeddings = []
            for lookup_id in entities:
                embedding = self.__copy_embedding(lookup_id, models)
                entities_pretrained_embeddings.append(embedding)
            if len(entities_pretrained_embeddings) > 0:
                entities_pretrained_embeddings = torch.stack(entities_pretrained_embeddings)
        if users:
            user_pretrained_embeddings = []
            for lookup_id in users:
                embedding = self.__copy_embedding(lookup_id, models, is_user=True)
                user_pretrained_embeddings.append(embedding)
            if len(user_pretrained_embeddings) > 0:
                user_pretrained_embeddings = torch.stack(user_pretrained_embeddings)
        return entities_pretrained_embeddings, user_pretrained_embeddings


    def get_entities_pretrained_embeddings(self, entity_lookup_ids):
        entity_hash_ids = [self.lookup_table[id_] for id_ in entity_lookup_ids]
        entity_embeddings = [self.entity_embeddings[id_] for id_ in entity_hash_ids]
        entity_embeddings = [torch.tensor(arr) if isinstance(arr, np.ndarray) else arr for arr in entity_embeddings]
        logging.info(f'\n\n\n\nNMM atomic files::::::: Entity embeddings length:::: {len(entity_embeddings)}')
        return torch.stack(entity_embeddings, dim=0)
        # return torch.tensor(entity_embeddings)


    def get_triplets(self, triplet_type):
        if triplet_type == LABEL.User_to_Entity:
            return self.__triplets[LABEL.User_to_Entity]
        elif triplet_type == LABEL.Entity_to_Entity:
            return self.__triplets[LABEL.Entity_to_Entity]
        elif triplet_type == LABEL.INTERACTION:
            return self.__triplets[LABEL.CF_Train][LABEL.INTERACTION]
        elif triplet_type == LABEL.MATCH:
            return self.__triplets[LABEL.CF_Train][LABEL.MATCH]
        elif triplet_type == LABEL.Preference:
            return self.__triplets[LABEL.Preference]


    def set_triplets(self, triplet_label, triplets):
        if triplet_label == LABEL.User_to_Entity:
            self.__triplets[LABEL.User_to_Entity] = triplets
        elif triplet_label == LABEL.Entity_to_Entity:
            self.__triplets[LABEL.Entity_to_Entity] = triplets
        elif triplet_label == LABEL.INTERACTION:
            self.__triplets[LABEL.CF_Train][LABEL.INTERACTION] = triplets
        elif triplet_label == LABEL.MATCH:
            self.__triplets[LABEL.CF_Train][LABEL.MATCH] = triplets
        elif triplet_label == LABEL.Preference:
            self.__triplets[LABEL.Preference] = triplets


    def prepare_to_train_from_scratch(self):
        logging.info("\n\n\nPreparing to Train from scratch...\n\n\n")
        self.user_profiles['is_trained'] = False
        self.user_profiles['is_interactions_trained'] = False
        self.__triplets[LABEL.Entity_to_Entity]['is_trained'] = False
        self.__triplets[LABEL.User_to_Entity]['is_trained'] = False
        self.__triplets[LABEL.CF_Train][LABEL.INTERACTION]['is_trained'] = False
        self.__triplets[LABEL.Preference]['is_trained'] = False


    def trained_successfully(self):
        self.user_profiles['is_trained'] = True
        self.user_profiles['is_interactions_trained'] = True
        self.__triplets[LABEL.Entity_to_Entity]['is_trained'] = True
        self.__triplets[LABEL.User_to_Entity]['is_trained'] = True
        self.__triplets[LABEL.CF_Train][LABEL.INTERACTION]['is_trained'] = True
        self.__triplets[LABEL.Preference]['is_trained'] = True


    def update_remap_ids(self, mapping):
        logging.info(f"\n\nNMMM::::: atomic files update remap ids")
        self.user_profiles['remap_id_a'] = self.user_profiles['lookup_id_a'].map(mapping)
        self.user_profiles['remap_id_p'] = self.user_profiles['lookup_id_p'].map(mapping)
        logging.info(f"\n\nNMMM::::: atomic files remap ids updated..")


    def create_event_catalog(self, event_id):
        event_catalog = Event_Catalog(self.zgid, event_id)
        if self.user_profiles.empty:
            raise Exception('No users are present in this organization.')
        all_event_ids = [item for sublist in self.user_profiles["event_ids"] for item in sublist]
        unique_event_ids = list(set(all_event_ids))
        logging.info(f'\n\n\n\n\nall user event ids:::: {unique_event_ids}')
        mask = self.user_profiles['event_ids'].apply(lambda event_ids: event_id in event_ids)
        logging.info(f'\n\n\n\n\nSum of mask: {sum(mask)}')
        event_catalog.users_catalog = self.user_profiles[mask].set_index('id')
        event_catalog_key = event_catalog.make_key(self.zgid, event_id=event_id)
        self.event_catalogs.add(event_catalog_key)
        logging.info(f'\n\n\n\n\nLength of user catalog: {event_catalog.users_catalog.shape[0]}, key: {event_catalog_key}')
        logging.info(f'\n\n\n\n\nevent id: {event_id}, event catalogs: {self.event_catalogs}')
        return event_catalog


    def update_and_save_event_catalogs(self):
        logging.info(f"\n\nNMMM::::: atomic files update and save event catalogs..")
        for key in self.event_catalogs:
            event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=key)
            updated_event_catalog = self.create_event_catalog(event_catalog.event_id)
            updated_event_catalog.save()
            logging.info(f"\n\nNMMM::::: atomic files saved event catalogue with key {key}")

    def update_trained_users(self):
        for key in self.event_catalogs:
            event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=key)
            updated_event_catalog = self.create_event_catalog(event_catalog.event_id)
            trained_users = updated_event_catalog.users_catalog.index.to_list()
            remap_ids = [(remap_id_a, remap_id_p) for remap_id_a, remap_id_p in zip(updated_event_catalog.users_catalog['remap_id_a'], updated_event_catalog.users_catalog['remap_id_p'])]
            trained_users = dict(zip(trained_users, remap_ids))
            NMM_Utils.set_trained_users(f'{CONST.ZOS_TRAINED_USERS}_{self.zgid}_{event_catalog.event_id}', trained_users)

    def update_trained_triplet_counts(self):
        entity_triplets_count = self.get_triplets(LABEL.Entity_to_Entity).shape[0]
        user_triplets_count = self.get_triplets(LABEL.User_to_Entity).shape[0]
        preference_triplets_count = self.get_triplets(LABEL.Preference).shape[0]
        interaction_triplets_count = self.get_triplets(LABEL.INTERACTION).shape[0]
        trained_triplet_counts = {
            LABEL.Entity_to_Entity: entity_triplets_count,
            LABEL.User_to_Entity: user_triplets_count,
            LABEL.Preference: preference_triplets_count,
            LABEL.INTERACTION: interaction_triplets_count
        }
        NMM_Utils.set_trained_triplet_counts(f'{CONST.ZOS_TRAINED_TRIPLET_COUNTS}_{self.zgid}', trained_triplet_counts)

    def get_untrained_triplets_count(self):
        key = f'{CONST.ZOS_TRAINED_TRIPLET_COUNTS}_{self.zgid}'
        trained_triplet_counts = NMM_Utils.get_trained_triplet_counts(key)

        all_ee_triplets_count = self.get_triplets(LABEL.Entity_to_Entity).shape[0]
        all_ue_triplets_count = self.get_triplets(LABEL.User_to_Entity).shape[0]
        all_pref_triplets_count = self.get_triplets(LABEL.Preference).shape[0]
        all_cf_train_count = self.get_triplets(LABEL.INTERACTION).shape[0]

        kg_E_E_count = abs(all_ee_triplets_count - trained_triplet_counts[LABEL.Entity_to_Entity])
        kg_U_E_count = abs(all_ue_triplets_count - trained_triplet_counts[LABEL.User_to_Entity])
        pref_kg_count = abs(all_pref_triplets_count - trained_triplet_counts[LABEL.Preference])
        cf_train_count = abs(all_cf_train_count - trained_triplet_counts[LABEL.INTERACTION])
        logging.info(f"\n\n\n\nAtomic Files ::::::::::: all triplet counts:: {all_ue_triplets_count}  {all_ee_triplets_count}  {all_pref_triplets_count}  {all_cf_train_count}")
        logging.info(f"\n\n\n\nAtomic Files ::::::::::: untrained triplets :: {kg_U_E_count}  {kg_E_E_count}  {pref_kg_count}  {cf_train_count}")
        untrained_triplets_count = kg_E_E_count + kg_U_E_count + pref_kg_count + cf_train_count
        return untrained_triplets_count

    def get_event_catalog(self, event_id):
        for key in self.event_catalogs:
            event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=key)
            if event_catalog.event_id == event_id:
                return event_catalog
        return None

    def delete_event_catalogs(self):
        for key in self.event_catalogs:
            event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=key)
            if event_catalog:
                event_catalog.users_catalog = pd.DataFrame(columns=self.user_profiles_default_columns)
                event_catalog.save()
        self.event_catalogs = set()




import logging
from abc import ABC

import pandas as pd
import random
import torch
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.data_sampler_dpkgnn\
    import DataSamplerDPKGNN
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants\
    import Triplet_Labels as LABEL
from ..utils.nmm_utils import NMM_Utils
from ..zos_objects.atomic_files import Atomic_Files

INTERACTIONS = 'interactions'
RECEIVED_INTERACTIONS = 'received_interactions'
MATCHED_INTERACTIONS = 'matched_interactions'

class Triplet_Sampler(DataSamplerDPKGNN):
    INTERACTIONS = INTERACTIONS
    RECEIVED_INTERACTIONS = RECEIVED_INTERACTIONS
    MATCHED_INTERACTIONS = MATCHED_INTERACTIONS

    def __init__(self):
        super().__init__()

        self.__E_E_sampled_triplets: dict = {}
        self.__U_E_sampled_triplets: dict = {}
        self.__Pref_sampled_triplets: dict = {}
        self.__C_F_samples: dict = {
            INTERACTIONS: pd.DataFrame(columns=['sender', 'receiver']),
            RECEIVED_INTERACTIONS: pd.DataFrame(columns=['sender', 'receiver']),
            MATCHED_INTERACTIONS: pd.DataFrame(columns=['sender', 'receiver']),
        }
        # These will be set in prepare_triplets method
        self.__total_triplets_count = 0

        # These will be set in get_loader method
        self.__kg_E_E_count = None
        self.__kg_U_E_count = None
        self.__pref_kg_count = None
        self.__cf_train_count = None
        self.__cf_test_count = None

    def get_kg_batch_data(self, data_loader, batch_size, kg_mode):
        # use self.E_E_sampled_triplets or self.U_E_sampled_triplets based on kg_mode
        h_mapping = data_loader.lookup_id_node_index_mappings
        t_mapping = data_loader.lookup_id_node_index_mappings

        kg = pd.DataFrame(columns=['h', 'r', 't'])
        if kg_mode == LABEL.Entity_to_Entity:
            # h_mapping = data_loader.entities_mappings
            # t_mapping = data_loader.entities_mappings
            relation_count = len(self.__E_E_sampled_triplets)
            batch_size_per_relation = batch_size//relation_count
            # batch_size_per_relation = batch_size
            for kg_for_relation in self.__E_E_sampled_triplets.values():
                kg_for_relation_sample = kg_for_relation.sample(batch_size_per_relation, replace=True)
                kg = pd.concat([kg, kg_for_relation_sample])
        else:
            # h_mapping = data_loader.users_mappings
            # t_mapping = data_loader.entities_mappings
            relation_count = len(self.__U_E_sampled_triplets)
            batch_size_per_relation = batch_size // relation_count
            # batch_size_per_relation = batch_size
            for kg_for_relation in self.__U_E_sampled_triplets.values():
                kg_for_relation_sample = kg_for_relation.sample(batch_size_per_relation, replace=True)
                kg = pd.concat([kg, kg_for_relation_sample])
        kg['neg_tail'] = kg['neg_tails'].apply(lambda x: random.choice(x))
        kg.drop(columns=['neg_tails'], inplace=True)
        # NMM_Utils.reverse_engineer_triplets_df(kg, data_loader)


        # kg = kg.applymap(self.data_loader.remap_id)

        # logging.info(f'\n\n\n\n\n\n\nkg[neg_tail] = {kg["neg_tail"].tolist()}')
        # logging.info(f'\n\nt_mapping = {t_mapping}')
        # mapped = kg['neg_tail'].map(t_mapping).tolist()
        # logging.info(f'\n\nmapped kg = {mapped}')
        batch_head = torch.LongTensor(list(kg['h'].map(h_mapping)))
        batch_relation = torch.LongTensor(list(kg['r']))
        batch_pos_tail = torch.LongTensor(list(kg['t'].map(t_mapping)))
        batch_neg_tail = torch.LongTensor(list(kg['neg_tail'].map(t_mapping)))
        return batch_head, batch_relation, batch_pos_tail, batch_neg_tail

    def get_explicit_pref_batch_data(self, data_loader, batch_size):
        def get_preference_triplets():
            h_mapping = data_loader.lookup_id_node_index_mappings
            t_mapping = data_loader.lookup_id_node_index_mappings
            kg = pd.DataFrame(columns=['h', 'r', 't', 'neg_tails'])
            relation_count = len(self.__Pref_sampled_triplets)
            if relation_count != 0:
                batch_size_per_relation = batch_size // relation_count
                for kg_for_relation in self.__Pref_sampled_triplets.values():
                    kg_for_relation_sample = kg_for_relation.sample(batch_size_per_relation, replace=True)
                    kg = pd.concat([kg, kg_for_relation_sample])
            kg['neg_tail'] = kg['neg_tails'].apply(lambda x: random.choice(x))
            kg.drop(columns=['neg_tails'], inplace=True)
            batch_head = torch.LongTensor(list(kg['h'].map(h_mapping)))
            batch_relation = torch.LongTensor(list(kg['r']))
            batch_pos_tail = torch.LongTensor(list(kg['t'].map(t_mapping)))
            batch_neg_tail = torch.LongTensor(list(kg['neg_tail'].map(t_mapping)))
            return batch_head, batch_relation, batch_pos_tail, batch_neg_tail

        batch_head, batch_relation, batch_pos_tail, batch_neg_tail = get_preference_triplets()
        preference_batch_data = batch_head, batch_relation, batch_pos_tail, batch_neg_tail
        return preference_batch_data

    def get_cf_batch_data(self, data_loader, batch_size):
        # use self.CF_sampled_triplets

        all_sender_users_a = list(self.__C_F_samples[INTERACTIONS]['sender'])
        all_sender_users_p = [i + 1 for i in all_sender_users_a]
        all_receiver_users_p = list(self.__C_F_samples[RECEIVED_INTERACTIONS]['receiver'])
        all_receiver_users_a = [i - 1 for i in all_receiver_users_p]

        def get_r_loss_ids():
            def get_matched_ids(batch_size):
                # get sample ids from interaction set.
                # logging.info(f'NMM Triplet Sampler:::::::::::::::::matched interactions set: {list(self.C_F_samples["matched_interactions"]["sender"])}')
                if self.__C_F_samples[MATCHED_INTERACTIONS]['sender'].empty:
                    return []
                ids = self.__C_F_samples[MATCHED_INTERACTIONS]['sender'].sample(batch_size, replace=True)
                return ids

            ids = get_matched_ids(batch_size)
            user_mch_ids_a = []
            user_mch_ids_p = []
            item_mch_ids_a = []
            item_mch_ids_p = []
            user_itr_ids_a = []
            user_itr_ids_p = []
            item_itr_ids_a = []
            item_itr_ids_p = []
            for id_ in ids:
                matched_ids = self.__C_F_samples[MATCHED_INTERACTIONS][self.__C_F_samples[MATCHED_INTERACTIONS]['sender'] == id_]['receiver'].iloc[0]
                selected_matched_id = random.choice(matched_ids)

                itr_2_ids = self.__C_F_samples[INTERACTIONS][self.__C_F_samples[INTERACTIONS]['sender'] == id_]['receiver'].iloc[0]
                itr_2_ids = list(set(itr_2_ids) - set(matched_ids))
                if len(itr_2_ids) == 0:
                    selected_itr_2 = random.choice(all_sender_users_p + all_receiver_users_p)
                else:
                    selected_itr_2 = int(random.choice(itr_2_ids))

                itr_1_ids = self.__C_F_samples[RECEIVED_INTERACTIONS][self.__C_F_samples[RECEIVED_INTERACTIONS]['receiver'] == selected_matched_id]['sender'].iloc[0]
                itr_1_ids = [one for one in itr_1_ids if one != id_]
                if len(itr_1_ids) == 0:
                    selected_itr_1 = random.choice(all_sender_users_a + all_receiver_users_a)
                else:
                    selected_itr_1 = random.choice(itr_1_ids)

                user_mch_ids_a.append(data_loader.lookup_id_node_index_mappings[id_])
                user_mch_ids_p.append(data_loader.lookup_id_node_index_mappings[id_+1])
                item_mch_ids_p.append(data_loader.lookup_id_node_index_mappings[selected_matched_id])
                item_mch_ids_a.append(data_loader.lookup_id_node_index_mappings[selected_matched_id-1])
                user_itr_ids_a.append(data_loader.lookup_id_node_index_mappings[selected_itr_1])
                user_itr_ids_p.append(data_loader.lookup_id_node_index_mappings[selected_itr_1+1])
                item_itr_ids_p.append(data_loader.lookup_id_node_index_mappings[selected_itr_2])
                item_itr_ids_a.append(data_loader.lookup_id_node_index_mappings[selected_itr_2-1])


            user_mch_ids_a = torch.tensor(user_mch_ids_a)
            user_mch_ids_p = torch.tensor(user_mch_ids_p)
            item_mch_ids_a = torch.tensor(item_mch_ids_a)
            item_mch_ids_p = torch.tensor(item_mch_ids_p)
            user_itr_ids_a = torch.tensor(user_itr_ids_a)
            user_itr_ids_p = torch.tensor(user_itr_ids_p)
            item_itr_ids_a = torch.tensor(item_itr_ids_a)
            item_itr_ids_p = torch.tensor(item_itr_ids_p)
            return (user_mch_ids_a, user_mch_ids_p), (item_mch_ids_a, item_mch_ids_p), (user_itr_ids_a, user_itr_ids_p), (item_itr_ids_a, item_itr_ids_p)

        def get_cf_loss_ids():
            def get_interacted_ids(batch_size):
                # get sample ids from interaction set.
                # logging.info(f'NMM Triplet Sampler::::::::::::::::: interactions set: {list(self.C_F_samples["interactions"]["sender"])}')
                if self.__C_F_samples[INTERACTIONS]['sender'].empty:
                    return []
                ids = self.__C_F_samples[INTERACTIONS]['sender'].sample(batch_size, replace=True)
                return ids
            ids = get_interacted_ids(batch_size)
            user_ids_a = []
            user_ids_p = []
            item_pos_ids_a = []
            item_pos_ids_p = []
            item_neg_ids_a = []
            item_neg_ids_p = []
            for id_ in ids:
                itr_ids = self.__C_F_samples[INTERACTIONS][self.__C_F_samples[INTERACTIONS]['sender'] == id_]['receiver'].iloc[0]
                selected_itr = random.choice(itr_ids)

                neg_itr_ids_temp = self.__C_F_samples[INTERACTIONS][self.__C_F_samples[INTERACTIONS]['sender'] != id_]
                if neg_itr_ids_temp.empty:
                    selected_neg_id = random.choice(all_sender_users_p + all_receiver_users_p)
                else:
                    selected_neg_id = random.choice(list(neg_itr_ids_temp.explode('receiver')['receiver']))

                user_ids_a.append(data_loader.lookup_id_node_index_mappings[id_])
                user_ids_p.append(data_loader.lookup_id_node_index_mappings[id_+1])
                item_pos_ids_p.append(data_loader.lookup_id_node_index_mappings[selected_itr])
                item_pos_ids_a.append(data_loader.lookup_id_node_index_mappings[selected_itr-1])
                item_neg_ids_p.append(data_loader.lookup_id_node_index_mappings[selected_neg_id])
                item_neg_ids_a.append(data_loader.lookup_id_node_index_mappings[selected_neg_id-1])

            user_ids_a = torch.tensor(user_ids_a)
            user_ids_p = torch.tensor(user_ids_p)
            item_pos_ids_a = torch.tensor(item_pos_ids_a)
            item_pos_ids_p = torch.tensor(item_pos_ids_p)
            item_neg_ids_a = torch.tensor(item_neg_ids_a)
            item_neg_ids_p = torch.tensor(item_neg_ids_p)
            return (user_ids_a, user_ids_p), (item_pos_ids_a, item_pos_ids_p), (item_neg_ids_a, item_neg_ids_p)



        r_loss_ids = get_r_loss_ids()
        cf_loss_ids = get_cf_loss_ids()
        # logging.info(f'NMM Triplet Sampler::::::::::::::::: r_loss_ids: {r_loss_ids}')
        # logging.info(f'NMM Triplet Sampler::::::::::::::::: cf_loss_ids: {cf_loss_ids}')
        return r_loss_ids, cf_loss_ids

    def get_triplets_count(self, triplet_label):
        count = None
        if triplet_label == LABEL.Entity_to_Entity:
            count = self.__kg_E_E_count
        elif triplet_label == LABEL.User_to_Entity:
            count = self.__kg_U_E_count
        elif triplet_label == LABEL.Preference:
            count = self.__pref_kg_count
        elif triplet_label == LABEL.CF_Train:
            count = self.__cf_train_count
        elif triplet_label == LABEL.CF_Test:
            count = self.__cf_test_count
        else:
            raise Exception(f"Unknown Triplet label : {triplet_label}")
        if count is None:
            raise Exception("Nodes and Triplets are not prepared for training... Pls call prepare_triplets() method before it...")
        else:
            return count

    def is_eligible_for_cf_training(self):
        return self.get_triplets_count(LABEL.CF_Train) > 0 and not self.__C_F_samples[self.MATCHED_INTERACTIONS].empty

    @staticmethod
    def get_untrained_triplets_count(atomic_files: Atomic_Files):
        """ This method is deprecated and atomic files get_untrained_triplets_count method should be used instead."""
        e_e_triplets = atomic_files.get_triplets(LABEL.Entity_to_Entity)
        u_e_triplets = atomic_files.get_triplets(LABEL.User_to_Entity)
        explicit_preference_triplets = atomic_files.get_triplets(LABEL.Preference)
        interactions = atomic_files.get_triplets(LABEL.INTERACTION)

        untrained_users = atomic_files.user_profiles[(atomic_files.user_profiles['is_trained'] == False) | (atomic_files.user_profiles['is_interactions_trained'] == False)]
        untrained_users_ids = untrained_users['lookup_id_a'].tolist() + untrained_users['lookup_id_p'].tolist()
        u_e_triplets.loc[u_e_triplets['h'].isin(untrained_users_ids), 'is_trained'] = False

        filtered_e_e_triplets = e_e_triplets[e_e_triplets['is_trained'] == False].drop(columns=['is_trained'])
        filtered_u_e_triplets = u_e_triplets[u_e_triplets['is_trained'] == False].drop(columns=['is_trained'])
        filtered_explicit_preference_triplets = explicit_preference_triplets[explicit_preference_triplets['is_trained'] == False].drop(columns=['is_trained'])
        filtered_interaction_triplets = interactions[interactions['is_trained'] == False].drop(columns='is_trained')

        kg_E_E_count = len(filtered_e_e_triplets)
        kg_U_E_count = len(filtered_u_e_triplets)
        pref_kg_count = len(filtered_explicit_preference_triplets)
        cf_train_count = len(filtered_interaction_triplets.explode('receiver'))
        cf_test_count = 0
        logging.info(f"\n\n\n\nTriplet_Sampler::::::::::: untrained triplets :: {kg_U_E_count}  {kg_E_E_count}  {pref_kg_count}  {cf_train_count}")
        return kg_U_E_count + kg_E_E_count + pref_kg_count + cf_train_count + cf_test_count
        # return self.__total_triplets_count

    def prepare_triplets(self, atomic_files: Atomic_Files, untrained_only=False):
        lookup_table = atomic_files.lookup_table
        e_e_triplets = atomic_files.get_triplets(LABEL.Entity_to_Entity)
        u_e_triplets = atomic_files.get_triplets(LABEL.User_to_Entity)
        explicit_preference_triplets = atomic_files.get_triplets(LABEL.Preference)
        interactions = atomic_files.get_triplets(LABEL.INTERACTION)
        matched_interactions = atomic_files.get_triplets(LABEL.MATCH)

        # logging.info(f'NMM Triplet sampler::::::::::::::::::ee triplets: {e_e_triplets}')
        # logging.info(f'NMM Triplet sampler::::::::::::::::::ue triplets: {u_e_triplets}')

        if untrained_only:
            # set triplets of untrained users to False.
            self.is_untrained_triplets_sampler = True
            # untrained_users = atomic_files.user_profiles[(atomic_files.user_profiles['is_trained'] == False) | (atomic_files.user_profiles['is_interactions_trained'] == False)]
            # untrained_users_ids = untrained_users['lookup_id_a'].tolist() + untrained_users['lookup_id_p'].tolist()
            #
            # u_e_triplets.loc[u_e_triplets['h'].isin(untrained_users_ids), 'is_trained'] = False
            # user_related_entities = u_e_triplets[u_e_triplets['h'].isin(untrained_users_ids)]['t']
            # e_e_triplets.loc[e_e_triplets['h'].isin(user_related_entities) | e_e_triplets['t'].isin(user_related_entities), 'is_trained'] = False

            # 1. Fetch triplets where is_trained = False
            filtered_e_e_triplets = e_e_triplets[e_e_triplets['is_trained'] == False].drop(columns=['is_trained'])
            filtered_u_e_triplets = u_e_triplets[u_e_triplets['is_trained'] == False].drop(columns=['is_trained'])
            filtered_explicit_preference_triplets = explicit_preference_triplets[explicit_preference_triplets['is_trained'] == False].drop(columns=['is_trained'])

            # 2. Prepare cf interactions.
            self.__C_F_samples[INTERACTIONS] = interactions[interactions['is_trained'] == False].drop(columns='is_trained')
            self.__C_F_samples[MATCHED_INTERACTIONS] = matched_interactions[matched_interactions['sender'].isin(self.__C_F_samples[INTERACTIONS]['sender'])]
            self.__C_F_samples[RECEIVED_INTERACTIONS] = interactions.explode('receiver').groupby('receiver')['sender'].agg(list).reset_index()

        else:
            self.is_untrained_triplets_sampler = False
            filtered_e_e_triplets = e_e_triplets
            filtered_u_e_triplets = u_e_triplets
            filtered_explicit_preference_triplets = explicit_preference_triplets
            self.__C_F_samples[INTERACTIONS] = interactions
            self.__C_F_samples[MATCHED_INTERACTIONS] = matched_interactions
            self.__C_F_samples[RECEIVED_INTERACTIONS] = interactions.explode('receiver').groupby('receiver')['sender'].agg(list).reset_index()

        # 3. Prepare negative samples for untrained triplets.
        self.__E_E_sampled_triplets = self.__prepare_neg_samples(filtered_e_e_triplets, lookup_table)
        self.__U_E_sampled_triplets = self.__prepare_neg_samples(filtered_u_e_triplets, lookup_table)
        self.__Pref_sampled_triplets = self.__prepare_neg_samples(filtered_explicit_preference_triplets, lookup_table, same_entity_negatives=False)

        # logging.info(f"\n\n\nLookup Table : {lookup_table}")
        # logging.info(f"\n\n\nTriplets with negative samples : {self.__U_E_sampled_triplets}\n\n\n")

        self.__kg_E_E_count = len(filtered_e_e_triplets)
        self.__kg_U_E_count = len(filtered_u_e_triplets)
        self.__pref_kg_count = len(filtered_explicit_preference_triplets)
        self.__cf_train_count = len(self.__C_F_samples[INTERACTIONS].explode('receiver'))
        self.__cf_test_count = 0

        logging.info(f"\n\n\n\nTriplet_Sampler::::::::::: untrained triplets :: {self.__kg_U_E_count}  {self.__kg_E_E_count}  {self.__pref_kg_count}  {self.__cf_train_count}")
        self.__total_triplets_count = self.__kg_U_E_count + self.__kg_E_E_count + self.__pref_kg_count + self.__cf_train_count + self.__cf_test_count


    @staticmethod
    def __prepare_neg_samples(triplets, lookup_table, same_entity_negatives=True):
        lookup_table_df = pd.DataFrame({'lookup_id': lookup_table.keys(), 'og_id': lookup_table.values()})
        lookup_table_df['type_id'] = lookup_table_df['og_id'].apply(lambda x: x.split('-')[0])

        relations_to_fetch_data = list(triplets['r'].unique())
        data_sample = {}
        for relation in relations_to_fetch_data:
            kg_for_relation = triplets[triplets['r'] == relation]
            kg_for_relation.reset_index(inplace=True, drop=True)

            if same_entity_negatives:
                first_tail_value = kg_for_relation['t'].values[0]
                tail_entity = lookup_table_df[lookup_table_df['lookup_id'] == first_tail_value]['type_id'].iloc[0]
                all_tail = lookup_table_df[lookup_table_df['type_id'] == tail_entity]['lookup_id']
            else:
                all_entities_mask = lookup_table_df['og_id'].str.contains('-')
                all_tail = lookup_table_df[all_entities_mask]['lookup_id']

            groups = kg_for_relation.groupby('h')['t'].agg(list).reset_index()
            groups['r'] = relation
            groups['neg_tails'] = groups['t'].apply(lambda l: list(set(all_tail) - set(l)) if len(all_tail) > len(l) else list(all_tail))
            # groups['neg_tails'] = groups['neg_tails'].apply(lambda l: random.choices(l, k=max(30, len(l)//3)) if len(l)>30 else l)
            data_sample_for_relation = groups.explode('t')
            # data_sample_for_relation.rename(columns={'tail': 'pos_tail'}, inplace=True)
            data_sample[relation] = data_sample_for_relation
        return data_sample

    def prepare_nodes_and_triplets_for_training(self, config, user_lookup_id_a=None, user_lookup_id_p=None):
        users = set()
        entities = set()
        relations = set()
        triplets = {
            LABEL.Entity_to_Entity: pd.DataFrame(columns=['h', 'r', 't']),
            LABEL.User_to_Entity: pd.DataFrame(columns=['h', 'r', 't']),
            LABEL.Preference: pd.DataFrame(columns=['h', 'r', 't']),
            LABEL.CF_Train: tuple(),  # ()
            LABEL.CF_Test: tuple()  # ()
        }

        for relation, user_kg in self.__U_E_sampled_triplets.items():
            if user_lookup_id_a:
                user_kg = user_kg[user_kg['h'].isin([user_lookup_id_a, user_lookup_id_p])]
            users |= set(user_kg['h'])
            relations |= set(user_kg['r'])
            entities |= set(user_kg['t'])
            entities |= set(user_kg['neg_tails'].explode())
            triplets[LABEL.User_to_Entity] = pd.concat([triplets[LABEL.User_to_Entity], user_kg])
        for relation, entity_kg in self.__E_E_sampled_triplets.items():
            if user_lookup_id_a:
                user_related_entities = list(triplets[LABEL.User_to_Entity]['t'])
                entity_kg = entity_kg[
                    entity_kg['h'].isin(user_related_entities) | entity_kg['t'].isin(user_related_entities)]
            entities |= set(entity_kg['h'])
            relations |= set(entity_kg['r'])
            entities |= set(entity_kg['t'])
            entities |= set(entity_kg['neg_tails'].explode())
            triplets[LABEL.Entity_to_Entity] = pd.concat([triplets[LABEL.Entity_to_Entity], entity_kg])
        for relation, pref_kg in self.__Pref_sampled_triplets.items():
            if user_lookup_id_a:
                pref_kg = pref_kg[pref_kg['h'].isin([user_lookup_id_a, user_lookup_id_p])]
            users |= set(pref_kg['h'])
            relations |= set(pref_kg['r'])
            entities |= set(pref_kg['t'])
            entities |= set(pref_kg['neg_tails'].explode())
            triplets[LABEL.Preference] = pd.concat([triplets[LABEL.Preference], pref_kg])
        cf_user = list()
        cf_item = list()
        cf_user_dict = dict()
        for _, row in self.__C_F_samples[INTERACTIONS].iterrows():
            user_id, item_ids = row['sender'], row['receiver']
            if user_lookup_id_a and user_id == user_lookup_id_a:
                users.add(user_id)
            elif user_lookup_id_a is None:
                users.add(user_id)
            users |= set(item_ids)
            for item_id in item_ids:
                if user_lookup_id_a:
                    if item_id == user_lookup_id_p:
                        cf_user.append(user_id)
                        cf_item.append(item_id)
                elif user_lookup_id_a is None:
                    cf_user.append(user_id)
                    cf_item.append(item_id)
            cf_user_dict[user_id] = item_ids
        triplets[LABEL.CF_Train] = (cf_user, cf_item), cf_user_dict
        triplets[LABEL.CF_Test] = (list(), list()), dict()
        kg_count, user_kg_count, pref_kg_count, cf_train_count, cf_test_count = len(triplets[LABEL.Entity_to_Entity]), \
                                                                 len(triplets[LABEL.User_to_Entity]),\
                                                                 len(triplets[LABEL.Preference]), \
                                                                 len(triplets[LABEL.CF_Train][1].keys()), \
                                                                 len(triplets[LABEL.CF_Test][1].keys())

        # Update batch sizes based on the triplets counts
        if kg_count > 0: config.KG_TRAIN_BATCH_SIZE = config.set_batch_size(kg_count)
        if user_kg_count > 0: config.USERKG_TRAIN_BATCH_SIZE = config.set_batch_size(user_kg_count)
        if cf_train_count > 0: config.CF_TRAIN_BATCH_SIZE = config.set_batch_size(cf_train_count)

        users = list(users)
        entities = list(entities)
        relations = list(relations)
        logging.info(f"no of users : {len(users)}")
        logging.info(f"\n\n\n\n\n\n\n\nEntities::  {entities}")
        return users, entities, relations, triplets

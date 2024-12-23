import os, collections, logging
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from .loader_base import DataLoaderBase
from ..models.dpkgnn.dpkgnn_config import DPKGNN_CONFIG

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
    import Triplet_Labels as LABEL, Training_Mode


logging = logging.getLogger("REAS - Bilateral :::::: ")

class DataLoaderDPKGNN(DataLoaderBase):

    def __init__(self, config: DPKGNN_CONFIG, users, entities, relations, triplets, interaction_relation_id=0):
        print("DataLoaderDPKGNN initializing...")
        # CF data are obtained here
        logging.info(f"\n\n\n\nUsers : {len(users)} \t Entities: {len(entities)} \t relations: {len(relations)} \n\n\ntriplets : \n{triplets}\n\n\n")
        super().__init__(config)

        # Configurations
        self.kg_batch_size = config.KG_TRAIN_BATCH_SIZE
        self.user_kg_batch_size = config.USERKG_TRAIN_BATCH_SIZE
        self.pref_batch_size = config.PREF_TRAIN_BATCH_SIZE
        self.cf_batch_size = config.CF_TRAIN_BATCH_SIZE
        self.test_batch_size = config.TEST_BATCH_SIZE
        self.laplacian_type = config.LAPLACIAN_TYPE


        # Initialisation
        self.training_mode = None
        self.users, self.entities, self.relations = list(set(users)), list(set(entities)), list(set(relations))
        self.items = self.users
        self.users = list(np.unique(self.users))
        self.entities = list(np.unique(self.entities))
        self.entities_users = self.entities + self.users
        self.interaction_relation_id = interaction_relation_id


        # Update Triplets
        self.kg_entities_to_entities_triplets: pd.DataFrame = triplets[LABEL.Entity_to_Entity]
        self.kg_user_to_entities_triplets: pd.DataFrame = triplets[LABEL.User_to_Entity]
        self.pref_triplets: pd.DataFrame = triplets[LABEL.Preference]
        self.cf_triplets: pd.DataFrame = self.__prepare_cf_triplets(cf_data = triplets[LABEL.CF_Train])


        # Prepare Statistics
        self.__kg_statictics()
        self.__cf_statistic()
        self.__define_node_indices()


    def load(self, training_mode=None):
        # constructing CKG data for A_in
        relation_wise_h_t_pairs = self.__construct_triplets(training_mode)

        # Constructing A_in
        self.__create_adjacency_dict(relation_wise_h_t_pairs)
        self.__create_laplacian_dict()

    # Create Flow

    def __kg_statictics(self):
        self.n_users = len(self.users)
        self.n_entities = len(self.entities)
        self.n_relations = max(self.relations) + 1
        self.n_entities_users = len(self.entities_users)
        self.n_kg_train = self.kg_entities_to_entities_triplets.shape[0]

    def __cf_statistic(self):
        self.n_cf_train = self.cf_triplets.shape[0]

    def __define_node_indices(self):
        self.relations_ids = {v: u for u, v in enumerate(self.relations)}
        self.entities_mappings = {v: u for u, v in enumerate(self.entities)}
        self.users_mappings = {v: u for u, v in enumerate(self.users)}
        self.entities_users_ids = {v: u for u, v in enumerate(self.entities_users)}
        self.lookup_id_node_index_mappings = self.entities_users_ids
        self.node_index_lookup_id_mappings = self.entities_users
        # self.entities_indices = [self.lookup_id_node_index_mappings[lookup_id] for lookup_id in self.entities]
        # self.users_indices = [self.lookup_id_node_index_mappings[lookup_id] for lookup_id in self.users]

    def __prepare_cf_triplets(self, cf_data):
        if cf_data:
            cf_train_data, train_user_dict = cf_data
            # cf_train tuples to triplets
            user_np_arr = np.array(cf_train_data[0], dtype=np.int32)
            item_np_arr = np.array(cf_train_data[1], dtype=np.int32)
            cf_train_data = (
                user_np_arr,
                item_np_arr
            )

            # creating Bi-partite graph
            cf2kg_train_triplets = pd.DataFrame(columns=['h', 'r', 't'])
            cf2kg_train_triplets['h'] = cf_train_data[0]
            cf2kg_train_triplets['t'] = cf_train_data[1]
            cf2kg_train_triplets['r'] = self.interaction_relation_id

            # inverted
            cf2kg_train_data_reversed = cf2kg_train_triplets.copy()
            cf2kg_train_data_reversed.columns = ['t', 'r', 'h']

            # Adding to triplets df
            cf_triplets_df = pd.concat([cf2kg_train_triplets, cf2kg_train_data_reversed], ignore_index=True)
            return cf_triplets_df

    def __construct_triplets(self, training_mode):
        print("DataLoader_DPKGNN constructing data...")

        '''
            1. kg_data preparation: Adding inverse kg_data to kg_data
            2. Remapping user id to make user ids unique
            3. KG_Interaction data : Adding Interaction data in train and test split to KG data
            4. Making KG_DICT : from KG_Interaction data
                a. h -> [(t, r)]
                b. r -> [(h, t)]
                c. Ordered h, r, t tensors: from KG_Interaction data rows
                    i. h tensor
                    ii. r tensor
                    iii. t tensor
        '''
        e_e_triplets = False
        u_e_triplets = False
        cf_triplets = False
        pref_triplets = False

        if training_mode == Training_Mode.KG:
            e_e_triplets = True
        elif training_mode == Training_Mode.USER_KG:
            e_e_triplets = u_e_triplets = True
        else:
            e_e_triplets = u_e_triplets = cf_triplets = pref_triplets = True


        logging.info(f"\n\n\n"
                     f"Training Mode : {training_mode}\t"
                     f"Triplets to be trained :::: "
                     f"E-E : {e_e_triplets}\t"
                     f"U-E : {u_e_triplets}\t"
                     f"U-PREF : {pref_triplets}\t"
                     f"CF : {cf_triplets}"
                     f"\n\n\n")


        triplets_df = pd.DataFrame(columns=['h', 'r', 't'])

        if e_e_triplets:
            triplets_df = pd.concat([triplets_df, self.kg_entities_to_entities_triplets], ignore_index=True)

        if u_e_triplets:
            triplets_df = pd.concat([triplets_df, self.kg_user_to_entities_triplets], ignore_index=True)

        if pref_triplets:
            triplets_df = pd.concat([triplets_df, self.pref_triplets], ignore_index=True)

        if cf_triplets:
            triplets_df = pd.concat([triplets_df, self.cf_triplets], ignore_index=True)

        logging.info(f"\n\n\nDPKGNN Loader ::: #Triplets to be trained : {triplets_df.shape[0]}\n\nRelationships to be trained : {triplets_df['r'].unique().tolist()}")


        # Preparing for Adjacency matrix
        relation_wise_h_t_pairs = collections.defaultdict(tuple)
        for r in triplets_df.groupby('r'):
            relation = r[0]
            heads = r[1]['h'].map(self.lookup_id_node_index_mappings).tolist()
            tails = r[1]['t'].map(self.lookup_id_node_index_mappings).tolist()
            relation_wise_h_t_pairs[relation] = (heads, tails)

        return relation_wise_h_t_pairs


    def __convert_coo2tensor(self, coo):
        values = coo.data
        indices = np.vstack((coo.row, coo.col))

        i = torch.LongTensor(indices)
        v = torch.FloatTensor(values)
        shape = coo.shape
        return torch.sparse.FloatTensor(i, v, torch.Size(shape))

    def __create_adjacency_dict(self, relation_wise_h_t_pairs):
        print("DataLoader_DPKGNN creating adj matrix...")

        '''
            Making adjacency matrices for all relations with the heads and tails as vertical and horizontal axes
            Adjacency matrix of r1:
                    t1  t2  t3  ....
                h1  1
                h2      1
                h3          1
                .               .
                .                   .

                In the form of
                (h1, t1) 1
                (h2, t2) 1
                (h3, t3) 1
                .
                .
                .
        '''
        self.adjacency_dict = {}
        for r, ht_list in relation_wise_h_t_pairs.items():
            ''' r, (h_list, t_list) '''
            h_list, t_list = ht_list    # note: h and t here are adj_mapping ids not remap_ids or lookup_ids. but r is lookup id
            vals = [1] * len(h_list)
            n_entities_users = len(self.lookup_id_node_index_mappings)  # or self.n_entities_users
            adj = sp.coo_matrix((vals, (h_list, t_list)), shape=(n_entities_users, n_entities_users))
            self.adjacency_dict[r] = adj

    def __create_laplacian_dict(self):
        print("DataLoader_DPKGNN creating lap matrix...")

        def symmetric_norm_lap(adj):
            rowsum = np.array(adj.sum(axis=1))

            d_inv_sqrt = np.power(rowsum, -0.5).flatten()
            d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
            d_mat_inv_sqrt = sp.diags(d_inv_sqrt)

            norm_adj = d_mat_inv_sqrt.dot(adj).dot(d_mat_inv_sqrt)
            return norm_adj.tocoo()

        def random_walk_norm_lap(adj):
            rowsum = np.array(adj.sum(axis=1))

            d_inv = np.power(rowsum, -1.0).flatten()
            d_inv[np.isinf(d_inv)] = 0
            d_mat_inv = sp.diags(d_inv)

            norm_adj = d_mat_inv.dot(adj)
            return norm_adj.tocoo()

        if self.laplacian_type == 'symmetric':
            norm_lap_func = symmetric_norm_lap
        elif self.laplacian_type == 'random-walk':
            norm_lap_func = random_walk_norm_lap
        else:
            raise NotImplementedError

        self.laplacian_dict = {}
        for r, adj in self.adjacency_dict.items():
            self.laplacian_dict[r] = norm_lap_func(adj)
        if self.laplacian_dict:
            A_in = sum(self.laplacian_dict.values())
            self.A_in = self.__convert_coo2tensor(A_in.tocoo())
        # logging.info(f"\n\n\nAdjacency Matrix : \n\n{self.A_in.to_dense().tolist()}\n\n\n")


    # Update Flow

    # def __update_resources(self, new_loader):
    #     """
    #         The resources related to the current problem like Lookup tables, etc are updated/read here to keep it updated
    #
    #             1. Entities
    #             2. Users
    #             3. Relations
    #             4. ID mappings
    #     """
    #     # This code is highly Order-Variant
    #
    #     # 1. Entities
    #     for entity in new_loader.entities:
    #         if entity not in self.entities:
    #             self.entities_mappings[entity] = len(self.entities_mappings)
    #             self.entities.append(entity)
    #             # Especially these two lines
    #             self.entities_users_ids[entity] = len(self.entities_users_ids)
    #             self.entities_users.append(entity)
    #
    #     # 2. Users
    #     for user in new_loader.users:
    #         if user not in self.users:
    #             self.users_mappings[user] = len(self.users_mappings)
    #             self.users.append(user)
    #             # Especially these two lines
    #             self.entities_users_ids[user] = len(self.entities_users_ids)
    #             self.entities_users.append(user)
    #
    #     for relation in new_loader.relations:
    #         if relation not in self.relations:
    #             self.relations_ids[relation] = len(self.relations)
    #             self.relations.append(relation)
    #
    #     self.items = self.users
    #     self.lookup_id_node_index_mappings = self.entities_users_ids
    #     self.node_index_lookup_id_mappings = self.entities_users
    #
    #
    #
    # def __update_cf_data(self, new_loader):
    #     new_users, new_items = new_loader.cf_train_data
    #     new_users_test, new_items_test = new_loader.cf_test_data
    #
    #     self.cf_train_data = np.concatenate([self.cf_train_data[0], new_users]), np.concatenate([self.cf_train_data[1], new_items])
    #     self.cf_test_data = np.concatenate([self.cf_test_data[0], new_users_test]), np.concatenate([self.cf_test_data[1], new_items_test])
    #
    #     merged_dict = collections.defaultdict(list)
    #     for key, values in self.train_user_dict.items():    # Need to optimise
    #         merged_dict[key].extend(values.tolist())
    #         merged_dict[key] = list(np.unique(merged_dict[key]).astype(np.int32))
    #     for key, values in new_loader.train_user_dict.items():
    #         key = self.remap_id(new_loader.lookup_user_id(key))
    #         values = [self.remap_id(new_loader.lookup_user_id(one)) for one in values]
    #         merged_dict[key].extend(values)
    #         merged_dict[key] = list(np.unique(merged_dict[key]).astype(np.int32))
    #     self.train_user_dict = dict(merged_dict)
    #
    #     merged_dict = collections.defaultdict(list)
    #     for key, value in self.test_user_dict.items():
    #         merged_dict[key].extend(value)
    #         merged_dict[key] = list(np.unique(merged_dict[key]).astype(np.int32))
    #     for key, values in new_loader.test_user_dict.items():
    #         key = self.remap_id(new_loader.lookup_user_id(key))
    #         values = [self.remap_id(new_loader.lookup_user_id(one)) for one in values]
    #         merged_dict[key].extend(values)
    #         merged_dict[key] = list(np.unique(merged_dict[key]).astype(np.int32))
    #     self.test_user_dict = dict(merged_dict)
    #
    # def __update_kg_statistics(self, new_loader):
    #     self.n_users = len(self.users)
    #     self.n_entities = len(self.entities)
    #     self.n_relations = len(self.relations)
    #
    #     self.n_entities_users = len(self.entities_users)
    #     self.n_cf_train = len(self.cf_train_data[0])
    #     self.n_cf_test = len(self.cf_test_data[0])
    #     self.n_kg_train += new_loader.n_kg_train
    #     self.n_kg_train_with_users += new_loader.n_kg_train_with_users
    #
    # def __update_constructed_data(self, new_loader):
    #     # For Adjacency matrix
    #
    #     def node_index_reverse_mapping(node_index):
    #         lookup_id = new_loader.node_index_lookup_id_mappings[node_index]
    #         return self.lookup_id_node_index_mappings[lookup_id]
    #
    #     for r in new_loader.relation_wise_h_t_pairs:
    #         heads, tails = self.relation_wise_h_t_pairs[r] if r in self.relation_wise_h_t_pairs else ([], [])
    #         heads += list(map(node_index_reverse_mapping, new_loader.relation_wise_h_t_pairs[r][0]))
    #         tails += list(map(node_index_reverse_mapping, new_loader.relation_wise_h_t_pairs[r][1]))
    #         self.relation_wise_h_t_pairs[r] = (heads, tails)
    #
    #     # Construct CKG data in required formats - Attention mechanism
    #     #       KG
    #     self.h_list += list(map(new_loader.lookup_entity_id, new_loader.h_list))    # heads - Entities
    #     self.t_list += list(map(new_loader.lookup_entity_id, new_loader.t_list))    # tails - Entities
    #     self.r_list += list(map(new_loader.lookup_relation_id, new_loader.r_list))
    #
    #     #       User_KG
    #     self.h_userkg_list += list(map(new_loader.lookup_user_id, new_loader.h_userkg_list))    # heads - Users
    #     self.t_userkg_list += list(map(new_loader.lookup_entity_id, new_loader.t_userkg_list))  # tails - Entities
    #     self.r_userkg_list += list(map(new_loader.lookup_relation_id, new_loader.r_userkg_list))
    #
    #
    # # Public methods
    #
    # def remap_id(self, og_id):
    #     if og_id in self.entities_mappings:
    #         return self.entities_mappings[og_id]
    #     elif og_id in self.users_mappings:
    #         return self.users_mappings[og_id]
    #     elif og_id in self.relations_ids:
    #         return self.relations_ids[og_id]
    #     else:
    #         raise RuntimeError(f"Lookup table ID ({og_id}) not present in any directory. Pls check...")
    #
    # def lookup_user_id(self, user_remap_id):
    #     # Since remapid is an index of self.users, we can directly fetch it
    #     if len(self.users) > user_remap_id:
    #         return self.users[user_remap_id]
    #     else:
    #         raise RuntimeError(f"Unknown User remap_id : {user_remap_id}.")
    #
    # def lookup_entity_id(self, entity_remap_id):
    #     # Since remapid is an index of self.entities, we can directly fetch it
    #     if len(self.entities) > entity_remap_id:
    #         return self.entities[entity_remap_id]
    #     else:
    #         raise RuntimeError(f"Unknown Entity remap_id : {entity_remap_id}.")
    #
    # def lookup_relation_id(self, relation_remap_id):
    #     # Since remapid is an index of self.relations, we can directly fetch it
    #     if len(self.relations) > relation_remap_id:
    #         return self.relations[relation_remap_id]
    #     else:
    #         raise RuntimeError(f"Unknown Relation remap_id : {relation_remap_id}.")
    #
    # def augment(self, new_loader):
    #     """
    #         This will be called only during prediction where the new nodes been added to the system.
    #         But the loader in the memory has not yet been updated, So making some changes to the existing loader
    #         to accommodate the newly added nodes.
    #     """
    #     self.__update_resources(new_loader)
    #     self.__update_cf_data(new_loader)
    #     self.__update_kg_statistics(new_loader)
    #     self.__update_constructed_data(new_loader)
    #     self.__create_adjacency_dict()  # We can optimise this by updating only the new nodes
    #     self.__create_laplacian_dict()  # We can optimise this by updating only the new nodes


    def print_info(self, logging):
        logging.info('n_users:           %d' % self.n_users)
        # logging.info('n_items:           %d' % self.n_items)
        logging.info('n_entities:        %d' % self.n_entities)
        logging.info('n_entities_users:  %d' % self.n_entities_users)
        logging.info('n_relations:       %d' % self.n_relations)

        # logging.info('n_h_list:          %d' % len(self.h_list))
        # logging.info('n_t_list:          %d' % len(self.t_list))
        # logging.info('n_r_list:          %d' % len(self.r_list))

        logging.info('n_cf_train:        %d' % self.n_cf_train)
        # logging.info('n_cf_test:         %d' % self.n_cf_test)

        logging.info('n_kg_train:        %d' % self.n_kg_train)



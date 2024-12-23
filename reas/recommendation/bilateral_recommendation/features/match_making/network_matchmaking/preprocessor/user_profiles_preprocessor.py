import logging
import pandas as pd
import hashlib
from ..utils.nmm_utils import NMM_Utils

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
    import Triplet_Labels as LABEL


class UserProfiles_Preprocessor:

    def __init__(self, zg_id):
        self.zg_id = zg_id
        self.atomic_files = None

    @staticmethod
    def get_entity_hash_id(col_name, data):
        text_hash = hashlib.md5(str(data).encode()).hexdigest()
        col_name_hash = hashlib.md5(str(col_name).encode()).hexdigest()
        entity_hash_id = f'{col_name_hash[:5]}-{text_hash[:5]}'
        return entity_hash_id

    def __convert_data_to_entity_ids(self, data):
        entity_table = self.atomic_files.entity_table
        entity_embeddings = self.atomic_files.entity_embeddings

        for col_name in data.columns:
            is_category_column = (str(col_name).endswith("_category_A") or str(col_name).endswith("_category_B"))
            if col_name not in self.atomic_files.user_profiles_default_columns:
                # for i, value in enumerate(data[col_name]):
                for i in data[col_name].index:
                    value = data.at[i, col_name]
                    if isinstance(value, list):
                        list_updated = []
                        for x in value:
                            if not pd.isnull(x):
                                id_ = UserProfiles_Preprocessor.get_entity_hash_id(col_name, x)
                                if id_ not in entity_table:
                                    entity_table[id_] = x
                                    entity_embeddings[id_] = NMM_Utils.prepare_entity_embeddings(x, is_category_column)
                                list_updated.append(id_)
                            else:
                                list_updated.append(None)
                        data.at[i, col_name] = list_updated
                    else:
                        if not pd.isnull(value):
                            id_ = UserProfiles_Preprocessor.get_entity_hash_id(col_name, value)
                            if id_ not in entity_table:
                                entity_table[id_] = value
                                entity_embeddings[id_] = NMM_Utils.prepare_entity_embeddings(value, is_category_column)
                            data.at[i, col_name] = id_
        return data

    # def __prepare_entity_embeddings(self, entity, is_category_column=False):
    #     if is_category_column:
    #         sentence_embedding = self.__random_entity_embedding()
    #     else:
    #         sentence_embedding = model.encode(entity)
    #     reduced_embeddings = sentence_embedding[:NMM_CONFIG.EMBED_DIM]
    #     return reduced_embeddings
        # entity_pre_embeds = {}  # lookup_id : embeddings
        #
        # entity_names = self.entities['name']
        # entity_names = [entity_name for entity_name in entity_names if not (
        #         entity_name.endswith('_category_A') or entity_name.endswith('_category_B') or entity_name in [
        #     'relation', 'user_active', 'user_passive'])]
        # entity_ids = list(self.entities[self.entities['name'].isin(entity_names)]['id'])
        # entities_lookup_ids, entities_values = self.get_entities_lookup(entity_ids)
        # model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        # sentence_embeddings = model.encode(entities_values)
        # n_desired = self.data_loader.args.embed_dim
        # n_components = min(n_desired, sentence_embeddings.shape[0])
        # pca = PCA(n_components=n_components)
        # reduced_embeddings = pca.fit_transform(sentence_embeddings)
        # if n_desired > n_components:
        #     padding = n_desired - n_components
        #     zero_padding = np.zeros((sentence_embeddings.shape[0], padding))
        #     reduced_embeddings = np.hstack((reduced_embeddings, zero_padding))
        # for id_, embedding in zip(entities_lookup_ids, reduced_embeddings):
        #     entity_pre_embeds[self.data_loader.remap_id(id_)] = torch.tensor(embedding)
        # return entity_pre_embeds

    # def __random_entity_embedding(self):
    #     embedding_dim = NMM_CONFIG.EMBED_DIM
    #     entity_embedding = torch.empty(1, embedding_dim)
    #     init.xavier_uniform_(entity_embedding)
    #     embedding_for_entity = entity_embedding[0]
    #     return embedding_for_entity

    def __update_lookup_table(self, data, existing_users=False):
        lookup_table = self.atomic_files.lookup_table
        key = list(lookup_table.keys())[-1] + 1 if lookup_table else 0
        # add lookup for new users alone.
        if existing_users is False:
            for i in range(len(data)):
                lookup_table[key] = data['id_a'].iloc[i]
                key += 1
                lookup_table[key] = data['id_p'].iloc[i]
                key += 1
        # add entities to lookup table.
        for col_name in data.columns:
            if col_name not in self.atomic_files.user_profiles_default_columns:
                for value in data[col_name]:
                    if isinstance(value, list):
                        for x in value:
                            if not pd.isnull(x) and x not in lookup_table.values():
                                lookup_table[key] = x
                                key += 1
                    else:
                        if not pd.isnull(value) and value not in lookup_table.values():
                            lookup_table[key] = value
                            key += 1

    def __create_user_entities_kg(self, data):
        def apply_list_conversion(data):
            for column in data.columns:
                if column in self.atomic_files.list_columns_with_categories:
                    expanded_data = pd.DataFrame(data[column].to_list(), index=data.index)
                    expanded_data.columns = [f"{column}{i + 1}" for i in range(len(expanded_data.columns))]
                    data = pd.concat([data, expanded_data], axis=1)
                    data = data.drop(columns=[column])
            return data

        data = apply_list_conversion(data)
        kg_user_entities = pd.DataFrame(columns=['h', 'r', 't'])
        for column in data.columns:
            if column not in self.atomic_files.user_profiles_default_columns and '_category_A' not in column and '_category_B' not in column:
                column_name = ''.join(char for char in column if not char.isdigit())
                relationship = 'User_to_' + column_name
                values1 = list(zip(data['lookup_id_a'], [relationship] * len(data), data[column]))
                values2 = list(zip(data['lookup_id_p'], [relationship] * len(data), data[column]))
                temp_df1 = pd.DataFrame(values1, columns=['h', 'r', 't']).dropna()
                temp_df2 = pd.DataFrame(values2, columns=['h', 'r', 't']).dropna()
                kg_user_entities = pd.concat([kg_user_entities, temp_df1, temp_df2])
        kg_user_entities['t'] = kg_user_entities['t'].astype(int)
        return kg_user_entities

    def __create_entities_entities_kg(self, data):
        kg_entities_entities = pd.DataFrame(columns=['h', 'r', 't'])
        for column in data.columns:
            category_A = column + '_category_A'
            category_B = column + '_category_B'
            if column in self.atomic_files.list_columns:
                if category_A in data.columns:
                    relationship = f'{column}_to_{category_A}'
                    exploded_column = data.explode(column)[column]
                    exploded_column_category_A = data.explode(category_A)[category_A]
                    # values = list(zip(exploded_column, [relationship] * len(exploded_column), exploded_column_category_A))
                    values = [(col, relationship, category_A)
                              for col, relationship, category_A in
                              zip(exploded_column, [relationship] * len(exploded_column), exploded_column_category_A)
                              if not pd.isnull(category_A)]
                    temp_df = pd.DataFrame(values, columns=['h', 'r', 't']).dropna()
                    kg_entities_entities = pd.concat([kg_entities_entities, temp_df])
                if category_B in data.columns:
                    relationship = f'{column}_to_{category_B}'
                    exploded_column = data.explode(column)[column]
                    exploded_column_category_B = data.explode(category_B)[category_B]
                    # values = list(zip(exploded_column, [relationship] * len(exploded_column), exploded_column_category_B))
                    values = [(col, relationship, category_B)
                              for col, relationship, category_B in
                              zip(exploded_column, [relationship] * len(exploded_column), exploded_column_category_B)
                              if not pd.isnull(category_B)]
                    temp_df = pd.DataFrame(values, columns=['h', 'r', 't']).dropna()
                    kg_entities_entities = pd.concat([kg_entities_entities, temp_df])
            else:
                if category_A in data.columns:
                    relationship = f'{column}_to_{category_A}'
                    # values = list(zip(data[column], [relationship] * len(data), data[category_A]))
                    values = [(col, relationship, category_A)
                              for col, relationship, category_A in
                              zip(data[column], [relationship] * len(data), data[category_A])
                              if not pd.isnull(category_A)]
                    temp_df = pd.DataFrame(values, columns=['h', 'r', 't']).dropna()
                    kg_entities_entities = pd.concat([kg_entities_entities, temp_df])
                if category_B in data.columns:
                    relationship = f'{column}_to_{category_B}'
                    # values = list(zip(data[column], [relationship] * len(data), data[category_B]))
                    values = [(col, relationship, category_B)
                              for col, relationship, category_B in
                              zip(data[column], [relationship] * len(data), data[category_B])
                              if not pd.isnull(category_B)]
                    temp_df = pd.DataFrame(values, columns=['h', 'r', 't']).dropna()
                    kg_entities_entities = pd.concat([kg_entities_entities, temp_df])
        kg_entities_entities['t'] = kg_entities_entities['t'].astype(int)
        return kg_entities_entities

    def __update_relations_table(self, new_relations):
        relations_table = self.atomic_files.relations_table
        key = list(relations_table.keys())[-1] + 1 if relations_table else 2
        for relation in new_relations:
            if relation not in relations_table.values():
                logging.info(f'\n\n\n\nNMM User ProfilesPreprocessor:::::::::new relation found {relation}')
                relations_table[key] = relation
                key += 1
        # self.atomic_files.relations_table = relations_table

    def __map_relations_to_ids(self, kg_user_entities, kg_entities_entities):
        relations_table = self.atomic_files.relations_table
        reversed_relations_table = {v: k for k, v in relations_table.items()}
        kg_user_entities['r'] = kg_user_entities['r'].map(reversed_relations_table)
        kg_entities_entities['r'] = kg_entities_entities['r'].map(reversed_relations_table)
        return kg_user_entities, kg_entities_entities

    def __create_kg(self, data, existing_users=False):
        data_copy = data.copy()
        existing_u_e_kg = self.atomic_files.get_triplets(LABEL.User_to_Entity)
        existing_e_e_kg = self.atomic_files.get_triplets(LABEL.Entity_to_Entity)

        lookup_table = self.atomic_files.lookup_table
        reverse_lookup_table = {v: k for k, v in lookup_table.items()}

        # setting the lookupid column. This column will be used for creating user_kg.
        data_copy['lookup_id_a'] = data_copy['id_a'].map(reverse_lookup_table)
        data_copy['lookup_id_p'] = data_copy['id_p'].map(reverse_lookup_table)

        if existing_users:
            # remove the previous user triplets for existing users.
            existing_user_ids = data_copy['lookup_id_a'].to_list() + data_copy['lookup_id_p'].to_list()
            existing_u_e_kg = existing_u_e_kg[~existing_u_e_kg['h'].isin(existing_user_ids)]

        # replacing the column values with lookup ids.
        for col_name in data_copy.columns:
            if col_name not in self.atomic_files.user_profiles_default_columns:
                if col_name in self.atomic_files.list_columns_with_categories:
                    logging.info(f'\n\n\n\ncolumn name list ::: {col_name}')
                    data_copy[col_name] = data_copy[col_name].apply(
                        lambda l: [reverse_lookup_table.get(x, x) for x in l])
                else:
                    logging.info(f'\n\n\n\ncolumn name ::: {col_name}')
                    data_copy[col_name] = data_copy[col_name].map(reverse_lookup_table)

        kg_user_entities = self.__create_user_entities_kg(data_copy)
        kg_entities_entities = self.__create_entities_entities_kg(data_copy)
        logging.info(f'\n\n\n\nkg_user_entities ::::::: head: {kg_user_entities.head().to_dict()}')
        logging.info(f'\n\n\n\nkg_user_entities ::::::: tail: {kg_user_entities.tail().to_dict()}')
        logging.info(f'\n\n\n\nkg_entities_entities ::::::: head: {kg_entities_entities.head().to_dict()}')
        logging.info(f'\n\n\n\nkg_entities_entities ::::::: tail: {kg_entities_entities.tail().to_dict()}')
        self.__update_relations_table(list(kg_entities_entities['r'].unique()) + list(kg_user_entities['r'].unique()))
        kg_user_entities, kg_entities_entities = self.__map_relations_to_ids(kg_user_entities, kg_entities_entities)
        kg_user_entities['is_trained'] = False
        kg_entities_entities['is_trained'] = False

        # updating the existing triplets with new triplets.
        existing_u_e_kg = pd.concat([existing_u_e_kg, kg_user_entities])
        existing_e_e_kg = pd.concat([existing_e_e_kg, kg_entities_entities])
        self.atomic_files.set_triplets(LABEL.User_to_Entity, existing_u_e_kg)
        self.atomic_files.set_triplets(LABEL.Entity_to_Entity, existing_e_e_kg)

    def __preprocess(self, data, existing_users=False):
        data['id_a'] = data['id'].apply(lambda x: x + '_a')
        data['id_p'] = data['id'].apply(lambda x: x + '_p')
        logging.info('\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: Converting data into entity ids....')
        data = self.__convert_data_to_entity_ids(data)
        # logging.info(f'\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: entity table:::: head: {list(self.atomic_files.entity_table.items())[:10]}')
        # logging.info(f'\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: entity table:::: tail: {list(self.atomic_files.entity_table.items())[-10:]}')
        logging.info(f'\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: entity table:::: shape: {len(self.atomic_files.entity_table)}')

        logging.info('\n\nNMM User Profiles Preprocessor:::::::::::::::: Updating lookup table....')
        self.__update_lookup_table(data, existing_users=existing_users)
        logging.info(f'\n\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: lookup table ::::: head: {list(self.atomic_files.lookup_table.items())[:10]}')
        logging.info(f'\n\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: lookup table ::::: tail: {list(self.atomic_files.lookup_table.items())[-10:]}')
        logging.info('\n\nNMM User Profiles Preprocessor:::::::::::::::: Creating Knowledge graph....')
        self.__create_kg(data, existing_users=existing_users)

        data['is_trained'] = False
        data['is_interactions_trained'] = False
        return data

    def update_user_profiles(self, new_user_profiles: pd.DataFrame, atomic_files, event_id=None):
        self.atomic_files = atomic_files
        new_user_profiles.drop_duplicates(subset=['id'], keep='last', inplace=True)
        new_user_profiles['id'] = new_user_profiles['id'].astype(str)

        #### splitting user_profiles into two. Already existing users and new users.
        if not self.atomic_files.user_profiles.empty:
            existing_user_profiles = new_user_profiles[new_user_profiles['id'].isin(self.atomic_files.user_profiles['id'])]
            new_user_profiles = new_user_profiles[~new_user_profiles['id'].isin(self.atomic_files.user_profiles['id'])]
        else:
            existing_user_profiles = pd.DataFrame()

        #### entity and kg creation using both user profiles.
        if not new_user_profiles.empty: new_user_profiles = self.__preprocess(new_user_profiles)
        if not existing_user_profiles.empty: existing_user_profiles = self.__preprocess(existing_user_profiles, existing_users=True)
        if event_id:
            # register new event for the user.
            new_user_profiles['event_ids'] = [[event_id]] * len(new_user_profiles)
            if not existing_user_profiles.empty:
                # remapid and other ids are carried over bcos the model will be the same as previous. Once the model is trained, the remapids will be updated.
                existing_user_profiles_required_info = self.atomic_files.user_profiles[self.atomic_files.user_profiles['id'].isin(existing_user_profiles['id'])][['id', 'lookup_id_a', 'lookup_id_p', 'remap_id_a', 'remap_id_p', 'interactions', 'matched_interactions', 'event_ids']]
                logging.info(f'\n\n\n\nNMM User ProfilesPreprocessor:::::::::existing user required info columns: {existing_user_profiles_required_info.columns.tolist()}')
                logging.info(f'\n\n\n\nNMM User ProfilesPreprocessor:::::::::existing user columns before merging: {existing_user_profiles.columns.tolist()}')
                # No need to merge if information is already present in the existing user profiles.
                if 'lookup_id_a' not in existing_user_profiles:
                    existing_user_profiles = existing_user_profiles.merge(existing_user_profiles_required_info, on='id')
                    logging.info(f'\n\n\n\nNMM User ProfilesPreprocessor:::::::::existing user columns after merging: {existing_user_profiles.columns.tolist()}')
                    existing_user_profiles['event_ids'] = existing_user_profiles['event_ids'].apply(lambda l: l+[event_id] if event_id not in l else l)
        else:
            new_user_profiles['event_ids'] = [[]] * len(new_user_profiles)
        new_user_profiles['interactions'] = [[]]*len(new_user_profiles)
        new_user_profiles['matched_interactions'] = [[]]*len(new_user_profiles)

        #### setting lookup_id for user profiles using updated lookup_table.
        lookup_table = self.atomic_files.lookup_table
        reverse_lookup_table = {v: k for k, v in lookup_table.items()}
        if not new_user_profiles.empty:
            new_user_profiles['lookup_id_a'] = new_user_profiles['id_a'].map(reverse_lookup_table)
            new_user_profiles['lookup_id_p'] = new_user_profiles['id_p'].map(reverse_lookup_table)
            new_user_profiles['remap_id_a'] = None
            new_user_profiles['remap_id_p'] = None
        # if not existing_user_profiles.empty:
        #     existing_user_profiles['lookup_id_a'] = existing_user_profiles['id_a'].map(reverse_lookup_table)
        #     existing_user_profiles['lookup_id_p'] = existing_user_profiles['id_p'].map(reverse_lookup_table)

        #### resetting user profiles by appending new profiles and replacing existing profiles.
        user_profiles = self.atomic_files.user_profiles.copy()
        # logging.info(f'\n\n\n\nNMM User Profiles Preprocessor:::::::::::::::: existing user profile columns: {list(user_profiles.columns)}')
        user_profiles = pd.concat([user_profiles, new_user_profiles], ignore_index=True)
        if not existing_user_profiles.empty:
            user_profiles = user_profiles[~user_profiles['id'].isin(existing_user_profiles['id'])]
            user_profiles = pd.concat([user_profiles, existing_user_profiles], ignore_index=True)

        user_profiles.drop(columns=self.atomic_files.dropped_columns, inplace=True, errors='ignore')
        self.atomic_files.user_profiles = user_profiles

        # logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: new user profile created with columns: {list(new_user_profiles.columns)}')
        logging.info(f'\n\n\n\nNMM User ProfilesPreprocessor:::::::::::::::: no. of new users added: {len(new_user_profiles)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: no. of existing users updated: {len(existing_user_profiles)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: total number of users: {len(user_profiles)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: relations: {self.atomic_files.relations_table}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: relations count: {len(self.atomic_files.relations_table)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: list columns: {self.atomic_files.list_columns}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: dropped columns: {self.atomic_files.dropped_columns}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: lookup table size: {len(self.atomic_files.lookup_table)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: entity table size: {len(self.atomic_files.entity_table)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: entities_categories_maps count: {len(self.atomic_files.entities_categories_maps)}')
        logging.info(f'\n\nNMM User ProfilesPreprocessor:::::::::::::::: entities_numeric_bins count: {len(self.atomic_files.entities_numeric_bins)}')

        return self.atomic_files

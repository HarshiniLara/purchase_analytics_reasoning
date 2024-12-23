"""
    @authors : Balaji and Graison
    @emails : balaji.kr@zohocorp.com, graison.saji@zohocorp.com
"""

import hashlib
import logging
import sys
from time import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity

from resources.handlers.cache.crm_intellingencepy_cache_util import CrmIntelligencePyCacheUtil
from src.PurchaseAnalytics.reas.commons.common_utils import load_object_from_pycache

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_wrapper import DPKGNN_wrapper
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.loaders.loader_dpkgnn import DataLoaderDPKGNN

from ..zos_objects.atomic_files import Atomic_Files
from ..zos_objects.models import Models
from ..zos_objects.data_loader import Data_Loader
from ..zos_objects.event_catalog import Event_Catalog
from ..zos_objects.event_network_matchmaking import Event_Network_Matchmaking
from ..preprocessor.preprocessor import Preprocessor
from ..preprocessor.user_preference_preprocessor import UserPreferencePreprocessor
from ..utils.nmm_utils import NMM_Utils
from ..utils.nmm_config import NMM_CONFIG
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from .triplets_sampler import Triplet_Sampler
from ..zos_objects.new_attendees import New_Attendees

LOGGER = logging.getLogger("######### NMM Controller #########")
LABEL = CONST.LABEL
Training_Mode = CONST.Training_Mode
DLOADER = "data_loader"
MODEL = "models"
WRAP = "wrapper"
RECS = "recommendation_results"
Model_Cache = {}
zos_cls = {
    MODEL: Models,
    DLOADER: Data_Loader,
    RECS: Event_Network_Matchmaking
}

zos_cls_idfr = {
    Models: MODEL,
    Event_Network_Matchmaking: RECS,
    Data_Loader: DLOADER
}


class Network_Matchmaking_Controller:
    def __init__(self, zgid):
        self.zgid = zgid
        self.pycache_seg_name = CONST.PYCACHE_SEGMENT

    # Helper methods

    def __read_from_pycache(self, zos_object_cls=None, event_id=None, lazy_load=False):
        t1 = time()
        try:
            if zos_object_cls in zos_cls_idfr:
                # Preparing essentials
                zos_bucket_name = CONST.BUCKET_NAME
                zos_key = zos_object_cls.make_key(self.zgid, event_id=event_id) if event_id \
                    else zos_object_cls.make_key(self.zgid, idfr=zos_object_cls.key_idfr)
                LOGGER.info(f"###### NMM CONTROLLER ::: __read_from_pycache called for {zos_cls_idfr[zos_object_cls]} ######")

                # Reading Object from Pycache
                value = load_object_from_pycache(
                    segment_name=self.pycache_seg_name,
                    key=zos_key,
                    bucket_name=zos_bucket_name,
                    is_pickle_needed=True,
                    lazy_load_from_zos=lazy_load
                )

                # Validation and return
                if value is not None: LOGGER.info(f"###### NMM CONTROLLER ::: Object loaded from Pycache for key : {zos_key} is ::: {type(value)} ######")
                else: LOGGER.info(f'###### NMM CONTROLLER ::: PyCache value is None for {zos_key}. {"Object will be lazy loaded from ZOS" if lazy_load else ""} ######')
            else:
                raise Exception(f"Unknown Pycache object : {zos_object_cls}")

            t2 = time()
            LOGGER.info(f'##### NMM_CONTROLLER::: {zos_object_cls} loading time:: {t2 - t1:0.4f} s ######')
            # LOGGER.info(f'\n\n\n\n\nNMM CONTROLLER:: {zos_object_cls} SIZE = {self.format_size(self.deep_getsizeof(value))}')
            return value

        except Exception as e:
            logging.info(f"Exception while getting object in Pycache : {e}")
            return None



    @staticmethod
    def __sort_ids_by_scores(ids, scores):
        zipped_ = zip(ids, scores)
        sorted_ = sorted(zipped_, key=lambda x: x[1], reverse=True)
        return dict(sorted_)

    @staticmethod
    def __convert_dict_to_list(input_dict):
        return [{'attendee_id': attendee_id, 'score': score} for attendee_id, score in input_dict.items()]

    @staticmethod
    def convert_score_to_str(attendees_list):
        for attendee in attendees_list:
            attendee['score'] = str(attendee['score'])
        return attendees_list

    @staticmethod
    def __convert_attendee_profiles_to_dataframe(attendee_profiles: list):
        columns = list(set(item['column_name'] for profile in attendee_profiles for item in profile['profile']))
        df = pd.DataFrame(columns=columns)

        for profile in attendee_profiles:
            profile_data = pd.Series({item['column_name']: item['value'] for item in profile['profile']})
            profile_data[CONST.UPROF_COLS.ID] = profile['id']
            df = pd.concat([df, profile_data.to_frame().T], ignore_index=True)
        return df

    @staticmethod
    def __get_top_similar_users(user_embedding, other_user_embeddings, user_ids, top_n=10):
        similarity_scores = cosine_similarity([user_embedding], other_user_embeddings)
        top_n_indices = np.argsort(similarity_scores[0])[::-1][:top_n]
        # top_similar_users = [user_ids[i] for i in top_n_indices]
        top_similar_users = {user_ids[i]: similarity_scores[0][i] for i in top_n_indices}
        return top_similar_users

    @staticmethod
    def deep_getsizeof(obj, seen=None):
        """Recursively find the true size of an object, including private variables."""
        size = sys.getsizeof(obj)  # Base size
        if seen is None:
            seen = set()
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)

        # Handle tensors explicitly
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 0:  # 0-dimensional tensor (scalar)
                return size + sys.getsizeof(obj.item())  # Include the scalar value size
            else:  # Higher-dimensional tensor
                return size + obj.element_size() * obj.nelement()  # Include actual tensor data size

        # Recursively handle dictionaries
        if isinstance(obj, dict):
            size += sum(Network_Matchmaking_Controller.deep_getsizeof(k, seen) +
                        Network_Matchmaking_Controller.deep_getsizeof(v, seen)
                        for k, v in obj.items())

        # Recursively handle iterables
        elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray)):
            size += sum(Network_Matchmaking_Controller.deep_getsizeof(i, seen) for i in obj)

        # Include attributes of objects
        if hasattr(obj, '__dict__'):  # For objects with attributes
            size += Network_Matchmaking_Controller.deep_getsizeof(vars(obj), seen)
        elif hasattr(obj, '__slots__'):  # For objects using __slots__
            size += sum(Network_Matchmaking_Controller.deep_getsizeof(getattr(obj, attr), seen)
                        for attr in obj.__slots__ if hasattr(obj, attr))

        return size

    @staticmethod
    def format_size(size_bytes):
        """Convert the size from bytes to KB, MB, or GB as needed."""
        if size_bytes < 1024:
            return f"{size_bytes} bytes"
        elif size_bytes < 1024 ** 2:
            return f"{size_bytes / 1024:.2f} KB"
        elif size_bytes < 1024 ** 3:
            return f"{size_bytes / (1024 ** 2):.2f} MB"
        else:
            return f"{size_bytes / (1024 ** 3):.2f} GB"

    @staticmethod
    def split_into_batches(input_list, batch_size=1000):
        return [input_list[i:i + batch_size] for i in range(0, len(input_list), batch_size)]


    # Recommendation helper methods

    def __prepare_embeds(self, train_mode, nodes, Model, atomic_files):
        entities, users = nodes
        pretrained_embeddings = (None, None)

        if train_mode == Training_Mode.KG:
            if Model is None or (Model.model_kg is None):  # Fresh org or data
                entities_pre_embeddings = atomic_files.get_entities_pretrained_embeddings(entities)
                pretrained_embeddings = entities_pre_embeddings, None
            elif Model.model_kg:  # Model KG already exist/trained
                old_model = Model.model_kg
                pretrained_embeddings = atomic_files.get_pretrained_embeddings(nodes=nodes,
                                                                               models=(old_model, None))
        elif train_mode == Training_Mode.USER_KG:
            old_model = Model.model_user_kg
            reference_model = Model.model_kg
            pretrained_embeddings = atomic_files.get_pretrained_embeddings(nodes=nodes,
                                                                           models=(old_model, reference_model))
        elif train_mode == Training_Mode.PREF:
            old_model = Model.model_cf
            reference_model = Model.model_user_kg
            pretrained_embeddings = atomic_files.get_pretrained_embeddings(nodes=nodes,
                                                                           models=(old_model, reference_model))
        elif train_mode == Training_Mode.CF:
            old_model = Model.model_cf
            reference_model = Model.model_user_kg
            pretrained_embeddings = atomic_files.get_pretrained_embeddings(nodes=nodes,
                                                                           models=(old_model, reference_model))

        return pretrained_embeddings

    def __get_hash(self, column_name, value):
        col_name_hash = hashlib.md5(str(column_name).encode()).hexdigest()
        male_value_hash = hashlib.md5(str(value).encode()).hexdigest()
        actual_value = f'{col_name_hash[:5]}-{male_value_hash[:5]}'
        return actual_value

    def __prune_users_by_criteria(self, users_catalog, criteria_column: str, criteria_values: list):
        pruned_user_ids = users_catalog[users_catalog[criteria_column].isin(criteria_values)].index.to_list()
        return pruned_user_ids

        # male_hashed_value = self.__get_hash('gender', 'Male')
        # female_hashed_value = self.__get_hash('gender', 'Female')
        # if user_catalog[criteria_column] == male_hashed_value:
        #     same_gender_users = other_users_catalog[
        #         other_users_catalog[criteria_column] == male_hashed_value].index.to_list()
        # else:
        #     same_gender_users = other_users_catalog[
        #         other_users_catalog[criteria_column] == female_hashed_value].index.to_list()
        #
        # return user_ids

    def __explain_preferences(self, user_id):
        pass

    def __prediction_reasoning(self, target_user, recommended_users, users_catalog, model, wrapper):
        reasoning = {}
        # target_user_catalog = users_catalog.loc[target_user][0]
        # recommended_users_catalog = users_catalog.loc[recommended_users]
        # explainer = wrapper.explain(model=model, target_user_active_id=target_user_catalog['remap_id_a'],
        #                                         target_user_passive_id=target_user_catalog['remap_id_p'],
        #                                         recommended_users_active_ids=recommended_users_catalog['remap_id_a'].tolist(),
        #                                         recommended_users_passive_ids=recommended_users_catalog['remap_id_p'].tolist()
        #                             )
        # # resolve ids
        # explainer_detailed = {}
        # for _id in recommended_users:
        #     explainer_detailed[_id]
        #
        #
        # explainer[recommended_users_active_ids[idx]] = {
        #     'active_preference': list(active_preferences.keys())[:top_k],
        #     'passive_preference': list(passive_preferences.keys())[:top_k],
        #     'reciprocal_preference': list(reciprocal_preferences.keys())[:top_k]
        # }

        return reasoning


    ################## Recommend helper methods ##############
    def __prepare_data_for_prediction(self, attendee_ids, users_catalog, trained_users):
        """
        Given attendee_ids will be converted into ids suitable for GNN model predictions
        Returns:
            attendee_ids:- tuple of two lists, first list is active ids and second is passive ids.
            recommendable_ids:- same format as attendee_ids.
            recommendable_ids_catalog:- user_catalogue of trained users alone.
        """
        untrained_users = users_catalog.loc[users_catalog['is_trained'] == False].index.to_list()

        # temporary fix as event_catalog trained status is not reliable.
        untrained_users = list(set(untrained_users) - set(trained_users.keys()))
        logging.info(f'\n\n\nNMM Controller::::::: Untrained users::::: {len(untrained_users)}')

        recommendable_ids_catalog = users_catalog.drop(untrained_users)

        logging.info(f'\n\nNMM Controller::::::::::::No. of recommendable users: {len(recommendable_ids_catalog)}')

        # attendee_ids = [user_catalog['remap_id_a']], [user_catalog['remap_id_p']]
        # recommendable_ids = recommendable_ids_catalog['remap_id_a'].to_list(),  recommendable_ids_catalog['remap_id_p'].to_list()

        logging.info(f'\n\nNMM Controller::::::::::::attendee_ids:: {attendee_ids}')
        ### trained users object values is in tuple format. tuple[0] is remap_id_a and tuple[1] is remap_id_p.
        attendee_ids = [trained_users[attendee_id][0] for attendee_id in attendee_ids], [trained_users[attendee_id][1] for attendee_id in attendee_ids]
        recommendable_ids = [trained_users[attendee][0] for attendee in recommendable_ids_catalog.index], [trained_users[attendee][1] for attendee in recommendable_ids_catalog.index]

        return attendee_ids, recommendable_ids, recommendable_ids_catalog

    def __apply_criteria(self, users_catalog, attendee_id, domain=None):
        """
        Used to filter out some attendees from recommendable ids based on the particular domain.
        """
        pruned_users = []
        user_catalog = users_catalog.loc[attendee_id]

        if domain == 'dating':
            # logging.info("\n\n\nCustomising results for Dating app...")
            criteria_column = 'gender'
            male_hashed_value = self.__get_hash(criteria_column, 'Male')
            female_hashed_value = self.__get_hash(criteria_column, 'Female')
            if user_catalog[criteria_column] == male_hashed_value:
                pruned_users += self.__prune_users_by_criteria(users_catalog, criteria_column=criteria_column, criteria_values=[male_hashed_value])
            else:
                pruned_users += self.__prune_users_by_criteria(users_catalog, criteria_column=criteria_column, criteria_values=[female_hashed_value])
        elif domain == 'CRM':
            # logging.info("\n\n\nCustomising results for CRM...")
            pruned_users = []
        else:
            pass
            # logging.info("\n\n\nCustomising results for Others...")
        return pruned_users

    def __load_essentials(self, event_id, event_catalog:Event_Catalog = None, models=None):
        """
        Loads essentials for getting recommendations.
        Returns event_catalog, matchmaking_wrapper and models object.
        """
        t0 = time()
        ####### 1. Load Event Catalog
        if event_catalog is None:
            event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, event_id=event_id)
            if event_catalog is None:
                logging.info(f'\n\n\n\n\nCreating event catalogue:::::')
                event_catalog: Event_Catalog = Atomic_Files.load(Atomic_Files, self.zgid).create_event_catalog(event_id)
                event_catalog.save()
        ########
        t1 = time()
        ########## 2. Load Models.
        if not models:
            models = Models.load(Models, self.zgid)
            is_models_empty = (models is None or (models.model_kg is None))
            if is_models_empty: models = Models(self.zgid)
        ###########
        t2 = time()

        ########## 3. Prepare Wrapper
        feature_config = NMM_CONFIG()
        matchmaking_wrapper: DPKGNN_wrapper = DPKGNN_wrapper(model_config=feature_config)
        ###########

        ######### logs related to loading essentials.
        logging.info(f'\n\n\n\nNMM::Predict helper::::::::no. of users in current event: 'f'{event_catalog.users_catalog.shape[0]}')
        logging.info(f'\n\n\n\nTime taken for loading event catalogue: {t1 - t0:0.2f} s')
        logging.info(f'\n\n\n\nTime taken for loading models: {t2 - t1:0.2f} s')

        return event_catalog, matchmaking_wrapper, models

    def __predict_helper(self, event_id, attendee_id=None, event_catalog:Event_Catalog = None, models=None, domain=None, top_n=10):
        """ This method is deprecated and should not be used. __load_essentials function should be used instead and __apply_criteria
        should be used for pruning users """
        if attendee_id:
            # Random Recommendation.
            if attendee_id not in event_catalog.users_catalog.index:
                random_users = event_catalog.users_catalog.sample(n=min(top_n, event_catalog.users_catalog.shape[0]))
                random_users = random_users.index.to_list()
                random_users = {random_user: 0 for random_user in random_users}
                random_users = self.__convert_dict_to_list(random_users)
                return random_users, 0

            # Embeddings Similarity Recommendation
            user_catalog = event_catalog.users_catalog.loc[attendee_id]
            # logging.info(f"\n\n\nUser Catalog : {user_catalog}\n\n\n")
            trained_users = NMM_Utils.get_trained_users(key=f'{CONST.ZOS_TRAINED_USERS}_{self.zgid}_{event_id}')
            is_user_trained = True if attendee_id in trained_users.keys() else False
            if not is_user_trained or models is None:
            # if not user_catalog['is_trained'] or models is None:
                target_user_embedding = user_catalog['user_embedding']
                other_users = event_catalog.users_catalog.index.drop(attendee_id)
                if other_users.empty:
                    similar_users = {}
                else:
                    pruned_users = []
                    if domain == 'dating':
                        criteria_column = 'gender'
                        male_hashed_value = self.__get_hash(criteria_column, 'Male')
                        female_hashed_value = self.__get_hash(criteria_column, 'Female')
                        if user_catalog[criteria_column] == male_hashed_value:
                            pruned_users += self.__prune_users_by_criteria(
                                event_catalog.users_catalog.drop(attendee_id),
                                criteria_column=criteria_column,
                                criteria_values=[male_hashed_value])
                        else:
                            pruned_users += self.__prune_users_by_criteria(
                                event_catalog.users_catalog.drop(attendee_id),
                                criteria_column=criteria_column,
                                criteria_values=[female_hashed_value])

                    other_users = other_users.drop(pruned_users)
                    other_user_embeddings = event_catalog.users_catalog.loc[other_users]['user_embedding'].tolist()
                    similar_users = Network_Matchmaking_Controller.__get_top_similar_users(target_user_embedding,
                                                                                           other_user_embeddings,
                                                                                           other_users, top_n=top_n)
                    similar_users = self.__convert_dict_to_list(similar_users)
                return similar_users, 1

        return None, 2

    def __get_recommendations_from_user_interactions(self, user_interactions, essentials, recommendable_ids, recommendable_ids_catalog, top_n):
        """
        Gets GNN-based or embedding-based similarity recommendations based on recent attendee interactions.
        """
        event_catalog, matchmaking_wrapper, models, trained_users = essentials
        attendees_similar_to_interactions = {}
        for interacted_user in user_interactions[-1:]:
            interacted_user_catalog = event_catalog.users_catalog.loc[interacted_user]
            attendee_ids = [interacted_user_catalog['remap_id_a']], [interacted_user_catalog['remap_id_p']]
            if interacted_user_catalog['is_trained']:
                scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids, recommendable_user_ids=recommendable_ids, model=models.model_user_kg)
                similar_to_interacted_users = Network_Matchmaking_Controller.__sort_ids_by_scores(recommendable_ids_catalog.index, scores[0])
            else:
                # get similar users using similarity ...
                target_user_embedding = interacted_user_catalog['user_embedding']
                other_users = event_catalog.users_catalog.index.drop(interacted_user)
                other_user_embeddings = event_catalog.users_catalog.loc[other_users]['user_embedding'].tolist()
                similar_to_interacted_users = Network_Matchmaking_Controller.__get_top_similar_users(target_user_embedding, other_user_embeddings, other_users, top_n=top_n)
            for item, score in similar_to_interacted_users.items():
                if item in attendees_similar_to_interactions:
                    attendees_similar_to_interactions[item] += score
                else:
                    attendees_similar_to_interactions[item] = score
            attendees_similar_to_interactions = dict(sorted(attendees_similar_to_interactions.items(), key=lambda x: x[1], reverse=True))
        return attendees_similar_to_interactions

    def __combine_recommendations(self, attendees_like_him, attendees_with_similar_taste, attendees_similar_to_matched_interactions, attendees_similar_to_interactions, top_k=20):
        combined = {}

        all_recommendation = [
            attendees_like_him, attendees_with_similar_taste,
            attendees_similar_to_matched_interactions, attendees_similar_to_interactions
        ]
        # Round Robin algorithm
        for i in range(top_k):
            for rec_dict in all_recommendation:
                if i < len(rec_dict):
                    attendee_id = list(rec_dict.keys())[i]
                    score = rec_dict[attendee_id]
                    if attendee_id not in combined or score > combined[attendee_id]:
                        combined[attendee_id] = score
                if len(combined) >= top_k:
                    break
            else:
                continue
            break

        return combined

    def __categorize_recommendation_types(self, attendee_ids, event_catalog, models, trained_users):
        """
        Given attendee_ids will be grouped into three types based on some conditions.
        conditions:
        1. attendees_who_need_random_rec:- attendee_id is not present in users_catalog
        2. attendees_who_need_similarity_rec:- attendee is not trained or models itself is not present.
        3. attendees_who_need_model_rec:- if models is present and given attendee is trained.
        """
        random_recommendations = []
        similarity_recommendations = []
        model_recommendations = []
        is_user_trained = True if attendee_ids[0] in trained_users.keys() else False
        logging.info(f"\n\n\n########  is_user_trained:::: {is_user_trained} ::: models {models}")
        for attendee_id in attendee_ids:
            # if user is not present in event_catalogue, random recommendation should be given.
            if attendee_id not in event_catalog.users_catalog.index:
                random_recommendations.append(attendee_id)
                continue

            # if user is not trained or models is not present, embedding based recommendation should be given.
            is_user_trained = True if attendee_id in trained_users.keys() else False
            if not is_user_trained or models is None:
                similarity_recommendations.append(attendee_id)
                continue

            # give model recommendations if user is trained.
            if is_user_trained and models:
                model_recommendations.append(attendee_id)
                continue

        logging.info(f"\n\n\n########  attendees who need random recommendations:::: {len(random_recommendations)}")
        logging.info(f"\n\n########  attendees who need similarity recommendations:::: {len(similarity_recommendations)}")
        logging.info(f"\n\n########  attendees who need model recommendations:::: {len(model_recommendations)}")
        return {
            'attendees_who_need_random_rec': random_recommendations,
            'attendees_who_need_similarity_rec': similarity_recommendations,
            'attendees_who_need_model_rec': model_recommendations
        }
    ########################################################


    ################## Core Recommend methods ##############
    def __get_random_recommendations(self, attendee_ids, event_catalog, top_n=100):
        """
        Gets random recommendations for all the attendee_ids.
        Only combined_recommendations and attendees_like_him will be filled and others will be empty.
        """
        random_recommendations = []
        for attendee_id in attendee_ids:
            random_users = event_catalog.users_catalog.sample(n=min(top_n, event_catalog.users_catalog.shape[0]))
            random_users = random_users.index.to_list()
            random_users = {random_user: 0 for random_user in random_users}
            random_users = self.__convert_dict_to_list(random_users)
            recommendation = {
                'combined_recommendations': random_users,
                'attendees_like_him': random_users, 'attendees_with_similar_taste': [],
                'attendees_similar_to_matched_interactions': [],
                'attendees_similar_to_interactions': [], 'reasoning': []
            }
            random_recommendations.append({'attendee_id': attendee_id, 'recommendations': recommendation})
        return random_recommendations

    def __get_similarity_recommendations(self, attendee_ids, event_catalog, domain, top_n=100):
        """
        Gets top_n embedding-based similarity recommendations for all the attendee_ids.
        Only combined_recommendations and attendees_like_him will be filled and others will be empty.
        """
        similarity_recommendations = []
        for attendee_id in attendee_ids:
            user_catalog = event_catalog.users_catalog.loc[attendee_id]
            target_user_embedding = user_catalog['user_embedding']
            other_users = event_catalog.users_catalog.index.drop(attendee_id)
            if other_users.empty:
                similar_users = []
            else:
                pruned_users = []
                if domain == 'dating':
                    criteria_column = 'gender'
                    male_hashed_value = self.__get_hash(criteria_column, 'Male')
                    female_hashed_value = self.__get_hash(criteria_column, 'Female')
                    if user_catalog[criteria_column] == male_hashed_value:
                        pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog.drop(attendee_id), criteria_column=criteria_column, criteria_values=[male_hashed_value])
                    else:
                        pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog.drop(attendee_id), criteria_column=criteria_column, criteria_values=[female_hashed_value])

                other_users = other_users.drop(pruned_users)
                other_user_embeddings = event_catalog.users_catalog.loc[other_users]['user_embedding'].tolist()
                similar_users = Network_Matchmaking_Controller.__get_top_similar_users(target_user_embedding, other_user_embeddings, other_users, top_n=top_n)
                similar_users = self.__convert_dict_to_list(similar_users)
            recommendation = {
                'combined_recommendations': similar_users,
                'attendees_like_him': similar_users, 'attendees_with_similar_taste': [],
                'attendees_similar_to_matched_interactions': [],
                'attendees_similar_to_interactions': [], 'reasoning': []
            }
            similarity_recommendations.append({'attendee_id': attendee_id, 'recommendations': recommendation})
        return similarity_recommendations

    def __recommend_using_gnn(self, attendee_ids: list, essentials, domain, top_n=100):
        """
        Gets GNN recommendations for attendee_ids.
        Output is a list containing keys attendee_id and recommendations.
        recommendations is a dictionary containing five keys with values as list.
        1. combined_recommendations
        2. attendees_like_him
        3. attendees_with_similar_taste
        4. attendees_similar_to_matched_interactions
        5. attendees_similar_to_interactions
        Note:- top_n should be given for limiting the number of recommendations.
        """
        try:
            if len(attendee_ids) == 0:
                return []

            logging.info("\n\nRecommendation using GNN Model...\n\n")

            event_catalog, matchmaking_wrapper, models, trained_users = essentials
            users_catalog = event_catalog.users_catalog.loc[attendee_ids]
            users_interactions = []
            users_matched_interactions = []
            for attendee_id in attendee_ids:
                users_interactions.append(event_catalog.users_catalog.loc[event_catalog.users_catalog.index.isin(users_catalog.loc[attendee_id]['interactions'])].index.to_list())
                users_matched_interactions.append(event_catalog.users_catalog.loc[event_catalog.users_catalog.index.isin(users_catalog.loc[attendee_id]['matched_interactions'])].index.to_list())

            # Preparing data for prediction.
            attendee_ids_for_prediction, recommendable_ids_for_prediction, recommendable_ids_catalog = self.__prepare_data_for_prediction(attendee_ids=attendee_ids, users_catalog=event_catalog.users_catalog, trained_users=trained_users)
            logging.info(f'\n\n\n\nNMM_CONTROLLER::: attendee_ids:::: {len(attendee_ids_for_prediction[0])}, recommendable ids::: {len(recommendable_ids_for_prediction[0])}')

            ### bulk predicting for all attendee_ids using user_kg model
            logging.info("\n\nNMM_CONTROLLER:::. Calling predictions with UserKG model.\n\n")
            user_kg_scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids_for_prediction, recommendable_user_ids=recommendable_ids_for_prediction, model=models.model_user_kg)

            ### bulk predicting for all attendee_ids using cf model
            cf_scores = None
            if models.model_cf is not None:
                logging.info(f'\n\n\n\nNMM_CONTROLLER::: CF model is present. Calling predictions with CF model.')
                cf_scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids_for_prediction, recommendable_user_ids=recommendable_ids_for_prediction, model=models.model_cf)

            all_recommendations = []
            for attendee_index, attendee_id in enumerate(attendee_ids):
                recommendation = {}
                attendees_like_him = {}
                attendees_with_similar_taste = {}
                attendees_similar_to_matched_interactions = {}
                attendees_similar_to_interactions = {}

                pruned_users = self.__apply_criteria(users_catalog, attendee_id, domain)
                users_to_remove = [attendee_id] + pruned_users

                # Case 1 : Similar profiles
                attendees_like_him = Network_Matchmaking_Controller.__sort_ids_by_scores(recommendable_ids_catalog.index, user_kg_scores[attendee_index])
                attendees_like_him = {user_id: score for user_id, score in attendees_like_him.items() if user_id not in users_to_remove}



                #### These are not tested since interactions are not yet enabled.
                # Case 2 : Preferred Attendees based on Interactions
                if models.model_cf is not None and cf_scores is not None:
                    attendees_with_similar_taste = Network_Matchmaking_Controller.__sort_ids_by_scores(recommendable_ids_catalog.index, cf_scores[attendee_index])
                    attendees_with_similar_taste = {user_id: score for user_id, score in attendees_with_similar_taste.items() if user_id not in users_to_remove}

                # Case 3 : Similar ones to already Matched attendees
                if len(users_matched_interactions[attendee_index]) > 0:
                    attendees_similar_to_matched_interactions = self.__get_recommendations_from_user_interactions(users_matched_interactions[attendee_index], essentials, recommendable_ids_for_prediction, recommendable_ids_catalog, top_n)
                    attendees_similar_to_matched_interactions = {user_id: score for user_id, score in attendees_similar_to_matched_interactions.items() if user_id not in users_to_remove}

                # Case 4 : Similar ones to already Interacted attendees
                if len(users_interactions[attendee_index]) > 0:
                    attendees_similar_to_interactions = self.__get_recommendations_from_user_interactions(users_interactions[attendee_index], essentials, recommendable_ids_for_prediction, recommendable_ids_catalog, top_n)
                    attendees_similar_to_interactions = {user_id: score for user_id, score in attendees_similar_to_interactions.items() if user_id not in users_to_remove}

                ########


                combined_recommended_users = self.__combine_recommendations(attendees_like_him, attendees_with_similar_taste, attendees_similar_to_matched_interactions, attendees_similar_to_interactions, top_k=top_n)

                # Reasoning
                model_for_reasoning = models.model_cf if models.model_cf is not None else models.model_user_kg
                # reasoning = self.__prediction_reasoning(target_user=attendee_id, recommended_users=combined_recommended_users, users_catalog=event_catalog.users_catalog, model=model_for_reasoning, wrapper=matchmaking_wrapper)

                combined_recommended_users = self.__convert_dict_to_list(combined_recommended_users)
                attendees_like_him = self.__convert_dict_to_list(attendees_like_him)
                attendees_with_similar_taste = self.__convert_dict_to_list(attendees_with_similar_taste)
                attendees_similar_to_matched_interactions = self.__convert_dict_to_list(attendees_similar_to_matched_interactions)
                attendees_similar_to_interactions = self.__convert_dict_to_list(attendees_similar_to_interactions)

                recommendation['combined_recommendations'] = combined_recommended_users[:top_n]
                recommendation['attendees_like_him'] = attendees_like_him[:top_n]
                recommendation['attendees_with_similar_taste'] = attendees_with_similar_taste[:top_n]
                recommendation['attendees_similar_to_matched_interactions'] = attendees_similar_to_matched_interactions[:top_n]
                recommendation['attendees_similar_to_interactions'] = attendees_similar_to_interactions[:top_n]

                all_recommendations.append({'attendee_id': attendee_id, 'recommendations': recommendation})
            return all_recommendations
        except:
            logging.info("Error while recommendation using GNN.")
            raise Exception("Error while recommendation using GNN.")

    def __recommendation_fallback_for_api(self, event_id, attendee_id, top_N, domain=None):
        """
        This is a fallback method for inference api, incase the attendee id is not present in the event_recommendations.
        Only event_catalog is loaded and embedding-based similarity recommendation will be given.
        """
        recommendation = []
        LOGGER.info("###### Recommendation is being served from fallback method... ######")
        t0 = time()
        event_catalog : Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, event_id=event_id)
        if event_catalog is None:
            event_catalog = Event_Catalog(self.zgid, event_id)
        t1 = time()
        logging.info(f'\n\n\n\nNMM CONTROLLER:: event catalogue loading time = : {t1 - t0:0.2f} s')
        # logging.info(f'\n\n\n\n\nNMM CONTROLLER:: event_catalog SIZE = {self.format_size(self.deep_getsizeof(event_catalog))}')

        LOGGER.info(f'\n\n\nNo. Of users in the event = {event_catalog.users_catalog.shape[0]}')

        if event_catalog is not None:
            if attendee_id not in event_catalog.users_catalog.index:
                recommendations = self.__get_random_recommendations([attendee_id], event_catalog=event_catalog, top_n=top_N)
            else:
                recommendations = self.__get_similarity_recommendations([attendee_id], event_catalog=event_catalog, domain=domain,top_n=top_N)

            recommendation = [user_recommendation['recommendations'] for user_recommendation in recommendations]
        logging.info(f'\n\n\n\n\nNMM_CONTROLLER::: fallback recommend method for api END.::')

        return recommendation

    def __recommend(self, event_id, attendee_id, top_N, event_catalog:Event_Catalog = None, models=None, domain=None, bulk_recommend=False) -> list:
        """
        Gets the recommendations based on the criteria, can call this as single or bulk.
        1. If attendee id is not present in event_catague, random recommendations is given.
        2. If attendee id is present, but is not trained, embedding based similarity recommendadtion is given.
        3. If attendee id is present, and is trained before, gnn model based recommendation is given.

        Note:- This should not be used for api calls since all essentials are loaded and time taken might be high.
        """
        logging.info(f"########  NMM Controller: Getting recommendation for {attendee_id} from Models.")
        recommendation = []
        matchmaking_wrapper: DPKGNN_wrapper
        models: Models

        try:
            (event_catalog, matchmaking_wrapper, models) = self.__load_essentials(event_id, event_catalog=event_catalog, models=models)

            # logging.info(f'\n\n\n\n\nNMM CONTROLLER:: event_catalog SIZE = {self.format_size(self.deep_getsizeof(event_catalog))}')
            t1 = time()
            logging.info(f'\n\n\nNMM CONTROLLER:: model SIZE = {self.format_size(self.deep_getsizeof(models))}')
            t2 = time()
            logging.info(f'\n\n\n\nNMM CONTROLLER:: time taken for checking model size : {t2 - t1:0.2f} s')

            trained_users = NMM_Utils.get_trained_users(key=f'{CONST.ZOS_TRAINED_USERS}_{self.zgid}_{event_id}')
            essentials = (event_catalog, matchmaking_wrapper, models, trained_users)
            if bulk_recommend:
                attendee_ids = attendee_id
            else:
                attendee_ids = [attendee_id]

            # decide what type of recommendation to give for the attendees.
            recommendation_types = self.__categorize_recommendation_types(attendee_ids, event_catalog=event_catalog, models=models, trained_users=trained_users)

            random_recommendations = self.__get_random_recommendations(recommendation_types['attendees_who_need_random_rec'], event_catalog=event_catalog, top_n=top_N)
            t1 = time()
            similarity_recommendations = self.__get_similarity_recommendations(recommendation_types['attendees_who_need_similarity_rec'], event_catalog=event_catalog, domain=domain, top_n=top_N)
            t2 = time()
            model_recommendations = self.__recommend_using_gnn(attendee_ids=recommendation_types['attendees_who_need_model_rec'], essentials=essentials, domain=domain, top_n=top_N)
            t3 = time()

            logging.info(f'\n\n\n\n\nNMM_CONTROLLER::: Time taken for similarity recommendations:: {t2-t1:0.2f} s')
            logging.info(f'\n\n\n\n\nNMM_CONTROLLER::: Time taken for model recommendations:: {t3-t2:0.2f} s')
            recommendation = random_recommendations + similarity_recommendations + model_recommendations

            # This sorting is not needed since only one set of recommendations are present at a time.
            # recommendation = self.__sort_dicts_by_key_order(recommendation, 'attendee_id', attendee_ids)
            recommendation = [user_recommendation['recommendations'] for user_recommendation in recommendation]
            logging.info(f'\n\n\n\n\nNMM_CONTROLLER::: recommend method END.::')

            return recommendation

        except Exception as e:
            logging.info(f'\n\n\n\n\nNMM Exception::::::::::Exception occured while recommendation, {e}')
            return recommendation

    def __bulk_recommend(self, event_id, event_catalog, attendee_ids=None, models=None):
        """
        Bulk recommendation will be done for all attendee_ids in batches and updated in event_recommendations object.
        """
        Top_K = NMM_CONFIG.MAX_BULK_TOP_K
        logging.info("\n\n\n\n\n########  NMM Controller: Bulk Recommendation Flow. Start")
        event_recommendations: Event_Network_Matchmaking = Event_Network_Matchmaking.load(Event_Network_Matchmaking, self.zgid, event_id=event_id)
        if event_recommendations is None: event_recommendations = Event_Network_Matchmaking(self.zgid, event_id)
        # Prepare recommendations as bulk and add it one by one to event_recommendations.

        attendee_ids = event_catalog.users_catalog.index.to_list() if not attendee_ids else attendee_ids
        attendee_ids_in_batches = Network_Matchmaking_Controller.split_into_batches(attendee_ids)
        for batch, attendee_ids in enumerate(attendee_ids_in_batches):
            logging.info(f"\n\n\n\n\n########  NMM Controller: bulk recommend for batch {batch}")
            attendee_recommendations = self.__recommend(event_id, attendee_ids, Top_K, event_catalog=event_catalog, models=models, bulk_recommend=True)
            logging.info("\n\n\n\n\n########  NMM Controller: recommend method is completed. Setting event_recommendations")
            for idx, attendee_id in enumerate(attendee_ids):
                event_recommendations.set(attendee_id, attendee_recommendations[idx])
        logging.info("\n\n\n\n\n########  NMM Controller: Bulk Recommendation Flow. End")
        return event_recommendations
    ########################################################


    #################    API methods    #################

    ########### Create & Update Flows
    def new_user_creation(self, attendee_profiles: list, event_id: str):
        feature_config = NMM_CONFIG()

        ###############    Profile Preprocessing   ################
        # Converting attendee profiles to a Dataframe
        attendee_profiles = Network_Matchmaking_Controller.__convert_attendee_profiles_to_dataframe(attendee_profiles)
        logging.info(f'\n\n\n\n\nNMM Controller ::::: attendee profiles columns: {attendee_profiles.columns}')
        # Update attendee profiles df with existing Dataframe
        preprocessor = Preprocessor(self.zgid)
        atomic_files = preprocessor.update_user_profiles(attendee_profiles.copy(), event_id)
        # Update Event Catalog
        event_catalog = atomic_files.create_event_catalog(event_id)
        ############################################################

        ################    Bulk Recommendation     #################
        recommendations: Event_Network_Matchmaking = self.__bulk_recommend(event_id, event_catalog,
                                                                           attendee_ids=attendee_profiles[
                                                                               CONST.UPROF_COLS.ID].to_list())
        #############################################################

        ################    Saving Resources    #################
        # Save resources
        atomic_files.save()
        event_catalog.save()
        recommendations.save()
        recommendations.set_force_load(pycache_segment_name=self.pycache_seg_name)

        ##########################################################

        ################    Check Triplets for Retraining   ################
        # Prepare triplets
        untrained_triplets_count = atomic_files.get_untrained_triplets_count()
        # Check Triplets for retraining
        logging.info(f'\n\nNMM Controller::::::::: untrained triplets count: {untrained_triplets_count}')
        training_status = NMM_Utils.get_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}')

        if training_status == 0 and untrained_triplets_count >= feature_config.MIN_TRIPLETS_TO_RETRAIN:
            message = {'type': 'retrain', 'zg_id': self.zgid, 'event_id': event_id}
            # NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
            if NMM_Utils.publish_message_to_consumer(CONST.BULK_TRAINING_QUEUE, message):
                NMM_Utils.set_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}', value=1, expiry=NMM_CONFIG.TRAINING_STATUS_EXPIRY_THRESHOLD)
        ####################################################################

    def new_interaction_creation(self, interactions: list, event_id: str):
        feature_config = NMM_CONFIG()
        preprocessor = Preprocessor(self.zgid)
        # interactions = Network_Matchmaking_Controller.__convert_attendee_interactions_to_dataframe(interactions)
        atomic_files = preprocessor.update_interactions(interactions, event_id)
        event_catalog = atomic_files.create_event_catalog(event_id)

        # Save resources
        atomic_files.save()
        event_catalog.save()

        untrained_triplets_count = atomic_files.get_untrained_triplets_count()
        # Check Triplets for retraining
        logging.info(f'\n\nNMM Controller::::::::: untrained triplets count: {untrained_triplets_count}')
        training_status = NMM_Utils.get_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}')
        if training_status == 0 and untrained_triplets_count >= feature_config.MIN_TRIPLETS_TO_RETRAIN_INTERACTIONS:
            message = {
                'type': 'retrain',
                'zg_id': self.zgid,
                'event_id': event_id
            }
            if NMM_Utils.publish_message_to_consumer(CONST.BULK_TRAINING_QUEUE, message):
                NMM_Utils.set_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}', value=1, expiry=NMM_CONFIG.TRAINING_STATUS_EXPIRY_THRESHOLD)

    def add_user_preferences(self, attendee_id: str, preferences: list):
        feature_config = NMM_CONFIG()
        logging.info(f'\n\n\nAdding user preferences: {preferences} for user {attendee_id}')
        user_preference_preprocessor = UserPreferencePreprocessor(self.zgid)
        atomic_files, added_preferences_count = user_preference_preprocessor.update_user_preferences(attendee_id, preferences)
        atomic_files.save()

        updated_count = NMM_Utils.update_and_get_preference_addition_count(key=f'{CONST.REDIS_PREFERENCE_ADDITION_COUNT}_{self.zgid}', value=added_preferences_count)

        logging.info(f'\n\n\n\nNMM Controller::::::: preference addition count::: {updated_count}')
        # untrained_triplets_count = atomic_files.get_untrained_triplets_count()
        # Check Triplets for retraining
        # logging.info(f'\n\nNMM Controller::::::::: untrained triplets count: {untrained_triplets_count}')
        # get training queued status
        training_status = NMM_Utils.get_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}')
        if training_status == 0 and updated_count >= feature_config.MIN_TRIPLETS_TO_RETRAIN_PREFERENCES:
            message = {
                'type': 'retrain',
                'zg_id': self.zgid,
            }
            if NMM_Utils.publish_message_to_consumer(CONST.BULK_TRAINING_QUEUE, message):
                # training is queued.
                NMM_Utils.set_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}', value=1, expiry=NMM_CONFIG.TRAINING_STATUS_EXPIRY_THRESHOLD)
                NMM_Utils.reset_preference_addition_count(key=f'{CONST.REDIS_PREFERENCE_ADDITION_COUNT}_{self.zgid}')

        logging.info('\n\n\n\nNMM Controller::::::: user preferences added successfully')
    #################



    ########### Read Flows
    def get_recommendation_results_for_api(self, event_id, attendee_id, Required_TOP_K=10, domain=None) -> dict:
        """
        Retrieves the recommendations for attendee from event_recommendations.
        Incase if attendee id is not present, it will be loaded from fallback method.

        Note:- Only single attendee recommendation is allowed.
        """

        ###### recommendation output format.
        recommendation = {
            'combined_recommendations': [],
            'attendees_like_him': [], 'attendees_with_similar_taste': [],
            'attendees_similar_to_matched_interactions': [],
            'attendees_similar_to_interactions': [], 'reasoning': []
        }
        fallback = False
        ########

        ####### loading event_recommendations from pycache..

        if Required_TOP_K <= NMM_CONFIG.MAX_BULK_TOP_K:
            event_recommendations = self.__read_from_pycache(Event_Network_Matchmaking, event_id=event_id, lazy_load=True)
            LOGGER.info(f'\n\n\n\ntype of event_recommendations:::: {type(event_recommendations)}')
            if event_recommendations:
                recommendation, Obtained_TOP_K = event_recommendations.get(attendee_id)
                if recommendation is None or len(recommendation['combined_recommendations']) == 0 or Obtained_TOP_K < Required_TOP_K:
                    fallback = True
            else:
                fallback = True
        else:
            fallback = True

        ############ Calls the fallback method to get embedding-based similarity recommendations.
        if fallback:
            recommendations = self.__recommendation_fallback_for_api(event_id, attendee_id, Required_TOP_K, domain=domain)
            recommendation = recommendations[0] if len(recommendations) > 0 else recommendation
        ###############

        LOGGER.info(f'\n\n\n\nRecommendation:::: {recommendation}')

        ############### Format the score values to str type since float value is not allowed.
        if recommendation:
            recommendation = {
                # section: recommendation[section][:Required_TOP_K] for section in recommendation
                section: self.convert_score_to_str(recommendation[section][:Required_TOP_K]) for section in recommendation
            }
        ################
        return recommendation

    def recommend_similar_to_favourite(self, event_id, attendee_id, favorite_attendee_id, domain=None):

        try:
            event_catalog, matchmaking_wrapper, models, similar_users, status = self.__predict_helper(event_id, attendee_id, domain=domain)

            if status == 0:
                logging.info(f"\n\n\n\n\nNMM Controller:::::::::::: Random Users::::::{similar_users}")
                # attendees_similar_to_favorite_attendee = {id_: 0 for id_ in similar_users}
                return similar_users, []
            # elif status == 1:
            #     logging.info(f"\n\n\n\n\nNMM Controller:::::::::::: Similar Users::::::{similar_users}")
            #     return list(similar_users.keys()), []

            user_catalog = event_catalog.users_catalog.loc[attendee_id]
            logging.info(f'\n\n\n\n\nNMM Controller:::::::::::: User Catalog: \n{user_catalog}')
            logging.info(f'\n\nNMM Controller:::::::::::: User Interactions: {user_catalog["interactions"]}')
            user_interactions = event_catalog.users_catalog.loc[
                event_catalog.users_catalog.index.isin(user_catalog['interactions'])].index.to_list()
            favorite_attendee_catalog = event_catalog.users_catalog.loc[favorite_attendee_id]

            attendee_ids = [user_catalog['remap_id_a']], [user_catalog['remap_id_p']]
            favorite_attendee_ids = [favorite_attendee_catalog['remap_id_a']], [favorite_attendee_catalog['remap_id_p']]
            untrained_users = event_catalog.users_catalog.loc[
                event_catalog.users_catalog['is_trained'] == False].index.to_list()

            # recommendable_ids_catalog = event_catalog.users_catalog.drop([attendee_id, favorite_attendee_id] + user_interactions + untrained_users)
            pruned_users = []
            if domain == 'dating':
                criteria_column = 'gender'
                male_hashed_value = self.__get_hash(criteria_column, 'Male')
                female_hashed_value = self.__get_hash(criteria_column, 'Female')
                if user_catalog[criteria_column] == male_hashed_value:
                    pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog,
                                                                   criteria_column=criteria_column,
                                                                   criteria_values=[male_hashed_value])
                else:
                    pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog,
                                                                   criteria_column=criteria_column,
                                                                   criteria_values=[female_hashed_value])
            elif domain == 'CRM':
                pruned_users = []
            recommendable_ids_catalog = event_catalog.users_catalog.drop([attendee_id, favorite_attendee_id] + untrained_users + pruned_users)
            recommendable_ids = recommendable_ids_catalog['remap_id_a'].to_list(), recommendable_ids_catalog[
                'remap_id_p'].to_list()

            if favorite_attendee_catalog['is_trained']:
                favourite_person_scores, _, _ = matchmaking_wrapper.predict(target_user_ids=favorite_attendee_ids,
                                                                            recommendable_user_ids=recommendable_ids,
                                                                            model=models.model_user_kg)
                attendees_similar_to_favorite_attendee = Network_Matchmaking_Controller.__sort_ids_by_scores(
                    recommendable_ids_catalog.index, favourite_person_scores[0])
            else:
                # get similar users using similarity ...
                target_user_embedding = favorite_attendee_catalog['user_embedding']
                other_users = event_catalog.users_catalog.index.drop(favorite_attendee_id)
                other_user_embeddings = event_catalog.users_catalog.loc[other_users]['user_embedding'].tolist()
                attendees_similar_to_favorite_attendee = Network_Matchmaking_Controller.__get_top_similar_users(
                    target_user_embedding, other_user_embeddings, other_users)
            attendees_similar_to_favorite_attendee_trained = {}
            attendees_similar_to_favorite_attendee_untrained = {}
            for k, v in attendees_similar_to_favorite_attendee.items():
                if k in untrained_users:
                    attendees_similar_to_favorite_attendee_untrained[k] = v
                else:
                    attendees_similar_to_favorite_attendee_trained[k] = v
            logging.info(f'\n\n\nFavorite attendees trained:::: {attendees_similar_to_favorite_attendee_trained}')
            logging.info(f'\n\n\nFavorite attendees untrained:::: {attendees_similar_to_favorite_attendee_untrained}')
            top_favorite_ids = list(attendees_similar_to_favorite_attendee_trained.keys())[:15]
            top_favorite_ids_scores = list(attendees_similar_to_favorite_attendee_trained.values())[:15]
            top_favorite_catalog = event_catalog.users_catalog.loc[top_favorite_ids]
            recommendable_ids = top_favorite_catalog['remap_id_a'].to_list(), top_favorite_catalog[
                'remap_id_p'].to_list()

            logging.info(
                f'\n\nNMM Controller:::::::::::: Top Favorite Users ::::::: \n{top_favorite_catalog.index.to_list()}')
            if models.model_cf is not None:
                logging.info('\n\n\nFinding preference to the current attendee.')
                interaction_scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids,
                                                                       recommendable_user_ids=recommendable_ids,
                                                                       model=models.model_cf)
                attendees_similar_to_favorite_attendee_trained = Network_Matchmaking_Controller.__sort_ids_by_scores(
                    top_favorite_catalog.index, top_favorite_ids_scores + interaction_scores[0])

            return list(attendees_similar_to_favorite_attendee_trained.keys()), list(
                attendees_similar_to_favorite_attendee_untrained.keys())

        except Exception as e:
            logging.info(f'\n\n\n\n\nNMM Exception::::::::::Exception occured while recommendation, {e}')
            return [], []

    def recommend_based_on_preferences(self, event_id, attendee_id, preferences: dict, domain=None):
        # try:
        event_catalog, matchmaking_wrapper, models, similar_users, status = self.__predict_helper(event_id, attendee_id, domain=domain)

        if status == 0:
            logging.info(f"\n\n\n\n\nNMM Controller:::::::::::: Random Users::::::{similar_users}")
            # attendees_with_matching_preferences = {id_: 0 for id_ in similar_users}
            return similar_users, [], []
        # elif status == 1:
        #     logging.info(f"\n\n\n\n\nNMM Controller:::::::::::: Similar Users::::::{similar_users}")
        #     return list(similar_users.keys())

        user_catalog = event_catalog.users_catalog.loc[attendee_id]
        logging.info(f'\n\n\n\n\nNMM Controller:::::::::::: User Catalog: \n{user_catalog}')
        logging.info(f'\n\nNMM Controller:::::::::::: User Interactions: {user_catalog["interactions"]}')
        user_interactions = event_catalog.users_catalog.loc[
            event_catalog.users_catalog.index.isin(user_catalog['interactions'])].index.to_list()

        attendee_ids = [user_catalog['remap_id_a']], [user_catalog['remap_id_p']]

        untrained_users = event_catalog.users_catalog.loc[
            event_catalog.users_catalog['is_trained'] == False].index.to_list()
        # recommendable_ids_catalog = event_catalog.users_catalog.drop([attendee_id] + user_interactions + untrained_users)
        pruned_users = []
        if domain == 'dating':
            criteria_column = 'gender'
            male_hashed_value = self.__get_hash(criteria_column, 'Male')
            female_hashed_value = self.__get_hash(criteria_column, 'Female')
            if user_catalog[criteria_column] == male_hashed_value:
                pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog,
                                                               criteria_column=criteria_column,
                                                               criteria_values=[male_hashed_value])
            else:
                pruned_users += self.__prune_users_by_criteria(event_catalog.users_catalog,
                                                               criteria_column=criteria_column,
                                                               criteria_values=[female_hashed_value])
        elif domain == 'CRM':
            pruned_users = []
        recommendable_ids_catalog = event_catalog.users_catalog.drop([attendee_id] + untrained_users + pruned_users)

        # filter recommendable_ids by preferences

        preferences_dict = {}
        for preference in preferences:
            column_name = preference['column_name']
            value = preference['value']
            if column_name not in preferences_dict:
                preferences_dict[column_name] = []
            if value not in preferences_dict[column_name]:
                preferences_dict[column_name].append(value)

        filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        category_A_filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        category_B_filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        filter_queries = []
        filter_queries_category_A = []
        filter_queries_category_B = []
        for column_name, values in preferences_dict.items():
            column_filters = []
            column_filters_category_A = []
            column_filters_category_B = []
            col_name_hash = hashlib.md5(str(column_name).encode()).hexdigest()
            column_category_A = column_name + '_category_A'
            column_category_B = column_name + '_category_B'
            for value in values:
                value_hash = hashlib.md5(str(value).encode()).hexdigest()
                hashed_value = f'{col_name_hash[:5]}-{value_hash[:5]}'
                if column_name in recommendable_ids_catalog.columns:
                    column_filters.append(filtered_recommendable_ids_catalog[column_name] == hashed_value)
                if column_category_A in recommendable_ids_catalog.columns:
                    category_A_value_hashed = event_catalog.users_catalog.loc[
                        event_catalog.users_catalog[column_name] == hashed_value, column_category_A].iloc[0]
                    column_filters_category_A.append(
                        category_A_filtered_recommendable_ids_catalog[column_category_A] == category_A_value_hashed)
                if column_category_B in recommendable_ids_catalog.columns:
                    category_B_value_hashed = event_catalog.users_catalog.loc[
                        event_catalog.users_catalog[column_name] == hashed_value, column_category_B].iloc[0]
                    column_filters_category_B.append(
                        category_B_filtered_recommendable_ids_catalog[column_category_B] == category_B_value_hashed)

            if column_filters:
                if len(column_filters) > 1:
                    filter_queries.append(pd.concat(column_filters, axis=1).any(axis=1))
                else:
                    filter_queries.append(column_filters[0])
            if column_filters_category_A:
                if len(column_filters_category_A) > 1:
                    filter_queries_category_A.append(pd.concat(column_filters_category_A, axis=1).any(axis=1))
                else:
                    filter_queries_category_A.append(column_filters_category_A[0])
            if column_filters_category_B:
                if len(column_filters_category_B) > 1:
                    filter_queries_category_B.append(pd.concat(column_filters_category_B, axis=1).any(axis=1))
                else:
                    filter_queries_category_B.append(column_filters_category_B[0])

        if filter_queries:
            filtered_recommendable_ids_catalog = filtered_recommendable_ids_catalog[
                pd.concat(filter_queries, axis=1).all(axis=1)]
        else:
            filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)
        if filter_queries_category_A:
            category_A_filtered_recommendable_ids_catalog = category_A_filtered_recommendable_ids_catalog[
                pd.concat(filter_queries_category_A, axis=1).all(axis=1)]
        else:
            category_A_filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)
        if filter_queries_category_B:
            category_B_filtered_recommendable_ids_catalog = category_B_filtered_recommendable_ids_catalog[
                pd.concat(filter_queries_category_B, axis=1).all(axis=1)]
        else:
            category_B_filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)

        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids: {filtered_recommendable_ids_catalog.index}')
        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids with category_A: {category_A_filtered_recommendable_ids_catalog.index}')
        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids with category_B: {category_B_filtered_recommendable_ids_catalog.index}')

        if models.model_cf is not None:
            recommendable_ids = filtered_recommendable_ids_catalog['remap_id_a'].to_list(), \
                                filtered_recommendable_ids_catalog['remap_id_p'].to_list()
            scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids,
                                                       recommendable_user_ids=recommendable_ids,
                                                       model=models.model_cf)
            attendees_with_matching_preferences = Network_Matchmaking_Controller.__sort_ids_by_scores(
                filtered_recommendable_ids_catalog.index, scores[0])

            recommendable_ids = category_A_filtered_recommendable_ids_catalog['remap_id_a'].to_list(), \
                                category_A_filtered_recommendable_ids_catalog['remap_id_p'].to_list()
            scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids,
                                                       recommendable_user_ids=recommendable_ids,
                                                       model=models.model_cf)
            attendees_with_matching_preferences_category_A = Network_Matchmaking_Controller.__sort_ids_by_scores(
                category_A_filtered_recommendable_ids_catalog.index, scores[0])

            recommendable_ids = category_B_filtered_recommendable_ids_catalog['remap_id_a'].to_list(), \
                                category_B_filtered_recommendable_ids_catalog['remap_id_p'].to_list()
            scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids,
                                                       recommendable_user_ids=recommendable_ids,
                                                       model=models.model_cf)
            attendees_with_matching_preferences_category_B = Network_Matchmaking_Controller.__sort_ids_by_scores(
                category_B_filtered_recommendable_ids_catalog.index, scores[0])

            return list(attendees_with_matching_preferences.keys()), list(
                attendees_with_matching_preferences_category_A.keys()), list(
                attendees_with_matching_preferences_category_B.keys())

        return filtered_recommendable_ids_catalog.index.to_list(), category_A_filtered_recommendable_ids_catalog.index.to_list(), category_B_filtered_recommendable_ids_catalog.index.to_list()

        # except Exception as e:
        #     logging.info(f'\n\n\n\n\nNMM Exception::::::::::Exception occured while recommendation, {e}')
        #     return [], [], []

    def filter_based_on_preferences(self, event_id, preferences: dict):
        # try:
        event_catalog, matchmaking_wrapper, models, similar_users, status = self.__predict_helper(event_id)

        untrained_users = event_catalog.users_catalog.loc[event_catalog.users_catalog['is_trained'] == False].index.to_list()
        pruned_users = []

        recommendable_ids_catalog = event_catalog.users_catalog.drop(untrained_users + pruned_users)

        # filter recommendable_ids by preference
        preferences_dict = {}
        for preference in preferences:
            column_name = preference['column_name']
            value = preference['value']
            if column_name not in preferences_dict:
                preferences_dict[column_name] = []
            if value not in preferences_dict[column_name]:
                preferences_dict[column_name].append(value)

        filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        category_A_filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        category_B_filtered_recommendable_ids_catalog = recommendable_ids_catalog.copy()
        filter_queries = []
        filter_queries_category_A = []
        filter_queries_category_B = []
        for column_name, values in preferences_dict.items():
            column_filters = []
            column_filters_category_A = []
            column_filters_category_B = []
            col_name_hash = hashlib.md5(str(column_name).encode()).hexdigest()
            column_category_A = column_name + '_category_A'
            column_category_B = column_name + '_category_B'
            # logging.info(f"\n\nEvent Catalog column : {event_catalog.users_catalog[column_name]}\n\n")


            def check_values(value, values_to_be_checked):
                logging.info(f"Check Values : {value}\t{values_to_be_checked}")
                if isinstance(value, list):
                    if isinstance(values_to_be_checked, list):
                        if len(values_to_be_checked) > 0:
                            return all(item in value for item in values_to_be_checked)
                        else:
                            return False
                    else: return values_to_be_checked in value
                else:
                    if isinstance(values_to_be_checked, list): return all(item == value for item in values_to_be_checked)
                    else: return value == values_to_be_checked

            hashed_values = []
            hashed_values_CAT_A = []
            hashed_values_CAT_B = []

            for value in values:
                value_hash = hashlib.md5(str(value).encode()).hexdigest()
                hashed_value = f'{col_name_hash[:5]}-{value_hash[:5]}'
                hashed_value_CAT_A = None
                hashed_value_CAT_B = None

                value_mask = event_catalog.users_catalog[column_name].apply(lambda x: check_values(x, hashed_value))
                ids_with_val_spotted = list(event_catalog.users_catalog[value_mask].index)
                if len(ids_with_val_spotted) > 0:
                    _id = ids_with_val_spotted[0]
                    if isinstance(event_catalog.users_catalog.loc[_id, column_name], list):
                        v_idx = event_catalog.users_catalog.loc[_id, column_name].index(hashed_value)
                        if column_category_A in recommendable_ids_catalog.columns: hashed_value_CAT_A = event_catalog.users_catalog.loc[_id, column_category_A][v_idx]
                        if column_category_B in recommendable_ids_catalog.columns: hashed_value_CAT_B = event_catalog.users_catalog.loc[_id, column_category_B][v_idx]
                    else:
                        if column_category_A in recommendable_ids_catalog.columns: hashed_value_CAT_A = event_catalog.users_catalog.loc[_id, column_category_A]
                        if column_category_B in recommendable_ids_catalog.columns: hashed_value_CAT_B = event_catalog.users_catalog.loc[_id, column_category_B]

                if hashed_value : hashed_values.append(hashed_value)
                if hashed_value_CAT_A : hashed_values_CAT_A.append(hashed_value_CAT_A)
                if hashed_value_CAT_B : hashed_values_CAT_B.append(hashed_value_CAT_B)


            # logging.info(f"\n\n\nhashed_values : {hashed_values}\n\n hashed_values_CAT_A : {hashed_values_CAT_A}\n\n")

            mask = filtered_recommendable_ids_catalog[column_name].apply(lambda x: check_values(x, hashed_values))
            mask_catA = filtered_recommendable_ids_catalog[column_category_A].apply(lambda x: check_values(x, hashed_values_CAT_A))
            mask_catB = filtered_recommendable_ids_catalog[column_category_B].apply(lambda x: check_values(x, hashed_values_CAT_B))

            column_filters.append(mask)
            column_filters_category_A.append(mask_catA)
            column_filters_category_B.append(mask_catB)

            if column_filters:
                if len(column_filters) > 1:
                    filter_queries.append(pd.concat(column_filters, axis=1).any(axis=1))
                else:
                    filter_queries.append(column_filters[0])
            if column_filters_category_A:
                if len(column_filters_category_A) > 1:
                    filter_queries_category_A.append(pd.concat(column_filters_category_A, axis=1).any(axis=1))
                else:
                    filter_queries_category_A.append(column_filters_category_A[0])
            if column_filters_category_B:
                if len(column_filters_category_B) > 1:
                    filter_queries_category_B.append(pd.concat(column_filters_category_B, axis=1).any(axis=1))
                else:
                    filter_queries_category_B.append(column_filters_category_B[0])


        if filter_queries:
            filtered_recommendable_ids_catalog = filtered_recommendable_ids_catalog[pd.concat(filter_queries, axis=1).all(axis=1)]
        else:
            filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)
        if filter_queries_category_A:
            category_A_filtered_recommendable_ids_catalog = category_A_filtered_recommendable_ids_catalog[pd.concat(filter_queries_category_A, axis=1).all(axis=1)]
        else:
            category_A_filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)
        if filter_queries_category_B:
            category_B_filtered_recommendable_ids_catalog = category_B_filtered_recommendable_ids_catalog[
                pd.concat(filter_queries_category_B, axis=1).all(axis=1)]
        else:
            category_B_filtered_recommendable_ids_catalog = pd.DataFrame(columns=recommendable_ids_catalog.columns)

        # logging.info(f"\n\n Entity table : {Atomic_Files.load(Atomic_Files, self.zgid).entities_categories_maps}\n\n\n")
        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids ({filtered_recommendable_ids_catalog.shape}): {filtered_recommendable_ids_catalog.index}')
        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids with category_A ({category_A_filtered_recommendable_ids_catalog.shape}): {category_A_filtered_recommendable_ids_catalog.index}')
        logging.info(
            f'\n\nNMM Controller:::::::::::: Filtered Recommendable ids with category_B ({category_B_filtered_recommendable_ids_catalog.shape}): {category_B_filtered_recommendable_ids_catalog.index}')

        attendees_with_matching_preferences = {}
        attendees_with_matching_preferences_category_A = {}
        attendees_with_matching_preferences_category_B = {}


        if models.model_user_kg is not None:
            recommendable_ids = filtered_recommendable_ids_catalog['remap_id_a'].to_list(), filtered_recommendable_ids_catalog['remap_id_p'].to_list()

            if len(recommendable_ids[0]) > 0:
                attendee_ids = [[recommendable_ids[0][0]], [recommendable_ids[1][0]]]
                scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids,recommendable_user_ids=recommendable_ids, model=models.model_user_kg)
                attendees_with_matching_preferences = Network_Matchmaking_Controller.__sort_ids_by_scores(filtered_recommendable_ids_catalog.index, scores[0])

                recommendable_ids = category_A_filtered_recommendable_ids_catalog['remap_id_a'].to_list(), category_A_filtered_recommendable_ids_catalog['remap_id_p'].to_list()
                scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids, recommendable_user_ids=recommendable_ids, model=models.model_user_kg)
                attendees_with_matching_preferences_category_A = Network_Matchmaking_Controller.__sort_ids_by_scores(category_A_filtered_recommendable_ids_catalog.index, scores[0])

                recommendable_ids = category_B_filtered_recommendable_ids_catalog['remap_id_a'].to_list(), category_B_filtered_recommendable_ids_catalog['remap_id_p'].to_list()
                scores, _, _ = matchmaking_wrapper.predict(target_user_ids=attendee_ids, recommendable_user_ids=recommendable_ids, model=models.model_user_kg)
                attendees_with_matching_preferences_category_B = Network_Matchmaking_Controller.__sort_ids_by_scores(category_B_filtered_recommendable_ids_catalog.index, scores[0])

                return list(attendees_with_matching_preferences.keys()), list(
                    attendees_with_matching_preferences_category_A.keys()), list(
                    attendees_with_matching_preferences_category_B.keys())

        return filtered_recommendable_ids_catalog.index.to_list(), category_A_filtered_recommendable_ids_catalog.index.to_list(), category_B_filtered_recommendable_ids_catalog.index.to_list()

        # except Exception as e:
        #     logging.info(f'\n\n\n\n\nNMM Exception::::::::::Exception occured while recommendation, {e}')
        #     return [], [], []
    #################



    ########### Train Flows
    def train_model(self, atomic_files=None, retraining=False, event_id=None):
        try:
            feature_config = NMM_CONFIG()

            # 1. Load Atomic Files from ZOS
            atomic_files = atomic_files if atomic_files is not None else Atomic_Files.load(Atomic_Files, self.zgid)
            if atomic_files is None: raise Exception(f"Atomic Files not found for ZGID : {self.zgid}")

            # 2. Prepare Atomic Files to train from scratch if not retraining
            if retraining is False: atomic_files.prepare_to_train_from_scratch()

            # 3. Prepare Triplet Sampler
            triplet_sampler = Triplet_Sampler()
            triplet_sampler.prepare_triplets(atomic_files)
            users, entities, relations, triplets = triplet_sampler.prepare_nodes_and_triplets_for_training(feature_config)
            trainable_triplet_sampler: Triplet_Sampler = triplet_sampler
            if retraining:
                untrained_triplet_sampler = Triplet_Sampler()
                untrained_triplet_sampler.prepare_triplets(atomic_files, untrained_only=True)
                _, _, _, _ = untrained_triplet_sampler.prepare_nodes_and_triplets_for_training(feature_config)
                trainable_triplet_sampler: Triplet_Sampler = untrained_triplet_sampler

            # 4. Prepare Wrapper & DataLoader
            matchmaking_wrapper: DPKGNN_wrapper = DPKGNN_wrapper(model_config=feature_config)
            data_loader_dpkgnn: DataLoaderDPKGNN = DataLoaderDPKGNN(feature_config, users, entities, relations, triplets)
            # data_loader_dpkgnn.atomic_files = atomic_files

            # data_loader: Data_Loader = Data_Loader(self.zgid)
            # data_loader.object = data_loader_dpkgnn
            # matchmaking_wrapper.data = data_loader_dpkgnn

            # 5. Train Models
            reference_model = None  # Global KG Model / EKG model
            pre_trained_embeddings = (None, None)
            models = Models.load(Models, self.zgid)
            is_models_empty = (models is None or (models.model_kg is None))
            if is_models_empty: models = Models(self.zgid)

            training_conditions = {
                Training_Mode.KG : trainable_triplet_sampler.get_triplets_count(LABEL.Entity_to_Entity) > 0,
                Training_Mode.USER_KG : trainable_triplet_sampler.get_triplets_count(LABEL.User_to_Entity) > 0,
                Training_Mode.PREF : trainable_triplet_sampler.get_triplets_count(LABEL.Preference) > 0,
                Training_Mode.CF : trainable_triplet_sampler.is_eligible_for_cf_training()
            }
            nodes = (entities, users)
            # data_loader_dpkgnn.load()

            if training_conditions[Training_Mode.KG]:
                logging.info("\n\n\n:::: Training KG ::::")
                data_loader_dpkgnn.load(Training_Mode.KG)
                # NMM_Utils.reverse_engineer_graph(data_loader_dpkgnn, atomic_files)
                pre_trained_embeddings = self.__prepare_embeds(train_mode=Training_Mode.KG, nodes=nodes, Model=models, atomic_files=atomic_files)
                models.model_kg = matchmaking_wrapper.train(training_mode=Training_Mode.KG,
                                                            data_loader=data_loader_dpkgnn,
                                                            data_sampler=trainable_triplet_sampler,
                                                            pretrained_embeddings=pre_trained_embeddings,
                                                            fine_tune=retraining)
            if training_conditions[Training_Mode.USER_KG]:
                logging.info("\n\n\n:::: Training UserKG ::::")
                data_loader_dpkgnn.load(Training_Mode.USER_KG)
                # NMM_Utils.reverse_engineer_graph(data_loader_dpkgnn, atomic_files)
                pre_trained_embeddings = self.__prepare_embeds(Training_Mode.USER_KG, nodes, models, atomic_files)
                models.model_user_kg = matchmaking_wrapper.train(training_mode=Training_Mode.USER_KG,
                                                                 data_loader=data_loader_dpkgnn,
                                                                 data_sampler=trainable_triplet_sampler,
                                                                 pretrained_embeddings=pre_trained_embeddings,
                                                                 fine_tune=retraining)
            if training_conditions[Training_Mode.PREF]:
                logging.info("\n\n\n:::: Training PREF ::::")
                data_loader_dpkgnn.load(Training_Mode.PREF)
                # NMM_Utils.reverse_engineer_graph(data_loader_dpkgnn, atomic_files)
                pre_trained_embeddings = self.__prepare_embeds(Training_Mode.PREF, nodes, models, atomic_files)
                models.model_cf = matchmaking_wrapper.train(training_mode=Training_Mode.PREF,
                                                            data_loader=data_loader_dpkgnn,
                                                            data_sampler=trainable_triplet_sampler,
                                                            pretrained_embeddings=pre_trained_embeddings,
                                                            fine_tune=retraining)
            if training_conditions[Training_Mode.CF]:
                logging.info("\n\n\n:::: Training CF ::::")
                data_loader_dpkgnn.load(Training_Mode.CF)
                # NMM_Utils.reverse_engineer_graph(data_loader_dpkgnn, atomic_files)
                pre_trained_embeddings = self.__prepare_embeds(Training_Mode.CF, nodes, models, atomic_files)
                models.model_cf = matchmaking_wrapper.train(training_mode=Training_Mode.CF,
                                                            data_loader=data_loader_dpkgnn,
                                                            data_sampler=trainable_triplet_sampler,
                                                            pretrained_embeddings=pre_trained_embeddings,
                                                            fine_tune=retraining)

            # 6. Update training status in Atomic Files
            atomic_files.trained_successfully()

            logging.info(f"\n\nNMMM: Triplets after training EE: \n\n{atomic_files.get_triplets(LABEL.Entity_to_Entity)}")
            logging.info(f"\nNMMM: Triplets after training UE: \n\n{atomic_files.get_triplets(LABEL.User_to_Entity)}")
            logging.info(f"\nNMMM: Triplets after training User Preferences: \n\n{atomic_files.get_triplets(LABEL.Preference)}")
            logging.info(f"\nNMMM: Triplets after training CF: \n\n{atomic_files.get_triplets(LABEL.INTERACTION)}")

            # 7. Update resources
            atomic_files.update_remap_ids(data_loader_dpkgnn.lookup_id_node_index_mappings)
            # atomic_files.update_and_save_event_catalogs()
            atomic_files.update_trained_users()
            atomic_files.update_trained_triplet_counts()

            # 7. Store Atomic Files, DataLoader, Models
            # logging.info(f"\n\nNMMM Controller ::::: saving atomic files")
            # atomic_files.save()
            logging.info(f"\n\nNMMM Controller ::::: saving models")
            models.save()
            logging.info(f"\n\nNMMM Controller ::::: set force load models")
            models.set_force_load(self.pycache_seg_name)
            # self.__set_force_load_with_object_name(MODEL)

            # 8. Update recommendations
            if event_id:
                logging.info(f"\n\nNMMM Controller ::::: updating bulk predictions..")
                event_catalog = atomic_files.get_event_catalog(event_id)
                event_recommendations = self.__bulk_recommend(event_id, event_catalog, models=models)
                event_recommendations.save()
                event_recommendations.set_force_load(self.pycache_seg_name)
                logging.info(f"\n\nNMMM Controller :::: bulk predictions updated..")
            else:
                for key in atomic_files.event_catalogs:
                    event_catalog: Event_Catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=key)
                    event_id = event_catalog.event_id
                    event_recommendations = self.__bulk_recommend(event_id, event_catalog, models=models)
                    event_recommendations.save()
                    event_recommendations.set_force_load(self.pycache_seg_name)
                    logging.info(f"\n\nNMMM Controller :::: bulk predictions updated for {event_id}")

            logging.info(f"\n\nNMMM Controller :::: Training completed successfully. END..")

        finally:
            # setting the training status to 0.
            NMM_Utils.set_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}', value=0, expiry=NMM_CONFIG.TRAINING_STATUS_EXPIRY_THRESHOLD)

    def bulk_training(self, attendee_profiles: pd.DataFrame, interactions: list, event_id: str):
        logging.info("Bulk Training Started...")

        preprocessor = Preprocessor(self.zgid)
        atomic_files = preprocessor.update_bulk_user_profiles(attendee_profiles, event_id)
        atomic_files.save()
        atomic_files = preprocessor.update_bulk_interactions(interactions)
        atomic_files.save()
        self.train_model(atomic_files)
    #################



    ########### Delete Flows
    def delete_user_preferences(self, attendee_id: str, delete_all_preferences: bool, preferences: list):
        user_preference_preprocessor = UserPreferencePreprocessor(self.zgid)
        atomic_files, deleted_preferences_count = user_preference_preprocessor.delete_user_preferences(attendee_id, delete_all_preferences, preferences)
        atomic_files.save()

        updated_count = NMM_Utils.update_and_get_preference_deletion_count(key=f'{CONST.REDIS_PREFERENCE_DELETION_COUNT}_{self.zgid}', value=deleted_preferences_count)

        feature_config = NMM_CONFIG()
        logging.info(f'\n\n\n\nNMM Controller::::::: preference deletion count::: {updated_count}')

        # start training if a lot of trained triplets are deleted.
        training_status = NMM_Utils.get_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}')
        if training_status == 0 and updated_count >= feature_config.MIN_TRIPLETS_TO_RETRAIN_PREFERENCES:
            message = {
                'type': 'retrain',
                'zg_id': self.zgid,
            }
            if NMM_Utils.publish_message_to_consumer(CONST.BULK_TRAINING_QUEUE, message):
                # training is queued.
                NMM_Utils.set_training_status_redis_key(key=f'{CONST.REDIS_TRAINING_STATUS}_{self.zgid}', value=1,
                                                        expiry=NMM_CONFIG.TRAINING_STATUS_EXPIRY_THRESHOLD)
                NMM_Utils.reset_preference_deletion_count(key=f'{CONST.REDIS_PREFERENCE_DELETION_COUNT}_{self.zgid}')
        logging.info(f'\n\n\n\nNMM Controller::::::::::::::  user preferences deleted successfully')

    def delete_attendees(self, attendee_ids: list, event_id=None):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zgid)
        if atomic_files is None: atomic_files = Atomic_Files(self.zgid)
        user_profiles = atomic_files.user_profiles
        logging.info(f'\n\n\nNMM CONTROLLER:::  total users in the organization: {len(user_profiles)}')
        logging.info(f'\n\n\nNMM CONTROLLER:::  event id: {event_id}')

        mask = user_profiles[CONST.UPROF_COLS.ID].isin(attendee_ids)
        Attendees = user_profiles[mask]
        if not Attendees.empty:
            if event_id is None:
                user_profiles.drop(Attendees.index, inplace=True)
                atomic_files.update_and_save_event_catalogs()

                # updating bulk recommendations for all events.
                all_events = user_profiles['event_ids'].explode().dropna().unique()
                for event in all_events:
                    self.delete_attendees_from_event_recommendations(atomic_files, event, attendee_ids)

            else:
                logging.info(f'\n\n\nNMM CONTROLLER::: before deleting attendee from event {user_profiles[CONST.UPROF_COLS.EVENTS].to_list()}')

                user_profiles.loc[mask, CONST.UPROF_COLS.EVENTS] = user_profiles.loc[mask, CONST.UPROF_COLS.EVENTS].apply(
                    lambda l: [x for x in l if x != event_id])
                logging.info(f'\n\n\nNMM CONTROLLER::: after deleting attendee from event {user_profiles[CONST.UPROF_COLS.EVENTS].to_list()}')
                event_catalog = atomic_files.create_event_catalog(event_id)

                # updating bulk recommendations for the given event.
                self.delete_attendees_from_event_recommendations(atomic_files, event_id, attendee_ids)

                event_catalog.save()
            atomic_files.save()
            if event_id:
                logging.info(f'\n\n\n\nNMM Controller:::::::::::::: Attendee IDs deleted successfully:\t{attendee_ids} from Event : {event_id}')
            else:
                logging.info(f'\n\n\n\nNMM Controller:::::::::::::: Attendee IDs deleted successfully:\t{attendee_ids}')
        else:
            logging.info(f'\n\n\n\nNMM Controller:::::::::::::: Attendee IDs not found:\t{attendee_ids}.')

    def delete_event(self, event_id: str):
        # delete users who attended this event.
        atomic_files = Atomic_Files.load(Atomic_Files, self.zgid)
        if atomic_files is None: atomic_files = Atomic_Files(self.zgid)
        user_profiles = atomic_files.user_profiles
        mask = user_profiles['event_ids'].apply(lambda event_ids: event_id in event_ids)

        user_profiles.loc[mask, CONST.UPROF_COLS.EVENTS] = user_profiles.loc[mask, CONST.UPROF_COLS.EVENTS].apply(
            lambda l: [x for x in l if x != event_id])

        event_key = Event_Catalog.make_key(self.zgid, event_id=event_id)
        if event_key in atomic_files.event_catalogs:
            atomic_files.event_catalogs.remove(event_key)
        event_catalog = Event_Catalog.load(Event_Catalog, self.zgid, key_name=event_key)
        event_catalog.users_catalog = None

        atomic_files.save()
        event_catalog.save()
        logging.info(f'\n\n\n\nNMM Controller::::::::::::::  {event_id} deleted successfully')

    def delete_org(self):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zgid)
        data_loader = Data_Loader.load(Data_Loader, self.zgid)
        models = Models.load(Models, self.zgid)

        # making bulk recommendations empty for all users for all events in the org.
        recommendation = {
            'combined_recommendations': [], 'attendees_like_him': [], 'attendees_with_similar_taste': [],
            'attendees_similar_to_matched_interactions': [],
            'attendees_similar_to_interactions': [], 'reasoning': []
        }

        if atomic_files:

            all_events = atomic_files.user_profiles['event_ids'].explode().dropna().unique()
            for event_id in all_events:
                event_catalog = atomic_files.get_event_catalog(event_id)
                event_recommendations: Event_Network_Matchmaking = Event_Network_Matchmaking.load(
                    Event_Network_Matchmaking, self.zgid, event_id=event_id)
                if event_recommendations is None: event_recommendations = Event_Network_Matchmaking(self.zgid, event_id)
                attendee_ids = event_catalog.users_catalog.index.to_list()
                for attendee_id in attendee_ids:
                    event_recommendations.set(attendee_id, recommendation)
                event_recommendations.save()
                event_recommendations.set_force_load(self.pycache_seg_name)

            atomic_files.user_profiles = pd.DataFrame(columns=atomic_files.user_profiles_default_columns)
            atomic_files.lookup_table = {}
            atomic_files.entity_table = {}
            atomic_files.relations_table = {}
            atomic_files.list_columns = []
            atomic_files.list_columns_with_categories = []
            atomic_files.entities_categories_maps = {}
            atomic_files.entity_embeddings = {}
            atomic_files.entities_numeric_bins = {}
            atomic_files.dropped_columns = []
            atomic_files.no_of_batches = 1
            atomic_files.set_triplets(LABEL.User_to_Entity, pd.DataFrame(columns=['h', 'r', 't', 'is_trained']))
            atomic_files.set_triplets(LABEL.Entity_to_Entity, pd.DataFrame(columns=['h', 'r', 't', 'is_trained']))
            atomic_files.set_triplets(LABEL.INTERACTION, pd.DataFrame(columns=['sender', 'receiver', 'is_trained']))
            atomic_files.set_triplets(LABEL.MATCH, pd.DataFrame(columns=['sender', 'receiver']))
            atomic_files.set_triplets(LABEL.Preference, pd.DataFrame(columns=['h', 'r', 't', 'is_trained']))
            atomic_files.delete_event_catalogs()
            atomic_files.save()
            logging.info(f'\n\n\n\nNMM Controller::::::::::::::  {self.zgid} atomic files deleted.')
        if data_loader:
            data_loader.object = None
            data_loader.save()
            logging.info(f'\n\n\n\nNMM Controller::::::::::::::  {self.zgid} data loader deleted.')
        if models:
            models.model_kg = None
            models.model_user_kg = None
            models.model_cf = None
            models.save()
            logging.info(f'\n\n\n\nNMM Controller::::::::::::::  {self.zgid} models deleted.')
        logging.info(f'\n\n\n\nNMM Controller::::::::::::::  {self.zgid} deleted successfully.')
    #################


    ############### Helper methods for initiating attendee creation message.
    @staticmethod
    def publish_attendee_creation_message(zg_id, event_id, profiles_info):
        message = {
            'type': 'new_user',
            'zg_id': zg_id,
            'event_id': event_id,
            'attendee_profiles': profiles_info,
        }
        logging.info(f'\n\n\n\n\n Publishing message to queue for zgid {zg_id} and event_id {event_id}')
        success = NMM_Utils.publish_message_to_consumer(CONST.RETRAINING_QUEUE, message)
        return success

    @staticmethod
    def initiate_attendee_creation(zg_id, event_id, profiles_info):
        Network_Matchmaking_Controller(zg_id).new_user_creation(profiles_info, event_id)
        return True

    @staticmethod
    def check_conditions_and_publish_message(new_attendees, zg_id, event_id, consumer_side_storage):
        if New_Attendees.is_conditions_satisfied(new_attendees, zg_id, event_id, consumer_side_storage):
            logging.info(f'\n\n\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}:: Threshold reached.')
            if consumer_side_storage:
                success = Network_Matchmaking_Controller.initiate_attendee_creation(zg_id, event_id, new_attendees[zg_id][event_id]['profiles_info'])
            else:
                success = Network_Matchmaking_Controller.publish_attendee_creation_message(zg_id, event_id, new_attendees[zg_id][event_id]['profiles_info'])
            if success:
                logging.info(f'\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}:: Message successfully published and data cleared.')
                new_attendees[zg_id][event_id] = {'last_entered_time': time(), 'profiles_info': []}

    def add_to_new_attendees_and_publish_message(self, event_id, attendee_profiles, consumer_side_storage=False, all_events=True, attendee_id=None):
        new_attendees = New_Attendees.initialize_new_attendees_object(self.zgid, event_id, consumer=consumer_side_storage)

        if attendee_id:
            attendee_ids_to_be_published = [profile['id'] for profile in new_attendees[self.zgid][event_id]['profiles_info']]
            logging.info(f'\n\n\nNMM::: NMM Controller:::: attendee_ids_to_be_published::: {attendee_ids_to_be_published}')

            if attendee_id in attendee_ids_to_be_published:
                logging.info(f'\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}::  attendee_id is present in the temporary storage.')
                if consumer_side_storage:
                    Network_Matchmaking_Controller.initiate_attendee_creation(self.zgid, event_id, new_attendees[self.zgid][event_id]['profiles_info'])
                else:
                    Network_Matchmaking_Controller.publish_attendee_creation_message(self.zgid, event_id, new_attendees[self.zgid][event_id]['profiles_info'])
                new_attendees[self.zgid][event_id] = {'last_entered_time': time(), 'profiles_info': []}
            else:
                logging.info(f'\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}::  attendee_id is not present in the temporary storage.')
        else:
            logging.info(f'\n\n\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}:: Adding users into temporary storage')
            logging.info(f'\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}:: Existing number of new attendees for {self.zgid}, {event_id} is {len(new_attendees[self.zgid][event_id]["profiles_info"])}')
            new_attendees[self.zgid][event_id]['profiles_info'] += attendee_profiles
            logging.info(f'\n\n\nNMM::: NMM Controller:::: consumer side storage:: {consumer_side_storage}:: Updated number of new attendees for {self.zgid}, {event_id} is {len(new_attendees[self.zgid][event_id]["profiles_info"])}')

            Network_Matchmaking_Controller.check_conditions_and_publish_message(new_attendees, self.zgid, event_id, consumer_side_storage)

            if all_events:
                for zg_id_ in new_attendees.keys():
                    for event_id_ in new_attendees[zg_id_].keys():
                        if event_id_ != event_id:
                            Network_Matchmaking_Controller.check_conditions_and_publish_message(new_attendees, zg_id_, event_id_, consumer_side_storage)

                logging.info(f'\n\n\n\nConditions checked for all orgs. consumer side storage:: {consumer_side_storage}::')
        new_attendees[self.zgid][event_id]['last_entered_time'] = time()
        New_Attendees.clear_empty_data_events(new_attendees)
        NMM_Utils.save_new_attendees_object(new_attendees, consumer=consumer_side_storage)
    ###################


    ######## Helper method for deleting attendees from event_recommendations object.
    def delete_attendees_from_event_recommendations(self, atomic_files, event_id, attendee_ids):
        empty_recommendation = {
            'combined_recommendations': [], 'attendees_like_him': [], 'attendees_with_similar_taste': [],
            'attendees_similar_to_matched_interactions': [],
            'attendees_similar_to_interactions': [], 'reasoning': []
        }

        event_recommendations: Event_Network_Matchmaking = Event_Network_Matchmaking.load(Event_Network_Matchmaking, self.zgid, event_id=event_id)
        if event_recommendations is None: event_recommendations = Event_Network_Matchmaking(self.zgid, event_id)

        # setting recommendations empty for attendees who are being deleted.
        for attendee_id in attendee_ids:
            event_recommendations.set(attendee_id, empty_recommendation)

        # removing these attendees and setting the updated list for other attendees.
        event_catalog = atomic_files.get_event_catalog(event_id)
        all_attendees = event_catalog.users_catalog.index
        t1 = time()
        for attendee in all_attendees:
            current_recommendation, top_n = event_recommendations.get(attendee, enable_logging=False)
            updated_recommendation = {}
            for section, rec in current_recommendation.items():
                filtered_rec = [item for item in rec if item['attendee_id'] not in attendee_ids]
                updated_recommendation[section] = filtered_rec
            event_recommendations.set(attendee, updated_recommendation)
        t2 = time()
        logging.info(f'\n\n\n\nNMM_CONTROLLER:::: time taken for updating event recommendations for {event_id}::  {t2 - t1:0.2f} s')
        event_recommendations.save()
        event_recommendations.set_force_load(self.pycache_seg_name)
    ###########

    ##############################################
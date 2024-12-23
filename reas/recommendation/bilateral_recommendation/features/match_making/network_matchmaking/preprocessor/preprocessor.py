import logging
import os
import pickle
from ast import literal_eval
from time import time

import pandas as pd

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.core.triplets_sampler import \
    Triplet_Sampler
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.preprocessor.user_entities_preprocessor import \
    Entities_Preprocessor
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.preprocessor.user_interactions_preprocessor import \
    Interactions_Preprocessor
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.preprocessor.user_profiles_preprocessor import \
    UserProfiles_Preprocessor
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.zos_objects.atomic_files import \
    Atomic_Files
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.zos_objects.triplet_sampler_wrapper import \
    Triplet_Sampler_Wrapper
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.preprocessor.profile_embedder import \
    Profile_Embedder

class Preprocessor:
    def __init__(self, zg_id):
        self.zg_id = zg_id
        self.user_profile_processor = UserProfiles_Preprocessor(zg_id)
        self.entities_processor = Entities_Preprocessor(zg_id)
        self.interactions_processor = Interactions_Preprocessor(zg_id)
        self.profile_embedder = Profile_Embedder()

    def load_atomic_files(self):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zg_id)
        if atomic_files is None:
            atomic_files = Atomic_Files(self.zg_id)
        return atomic_files

    def update_user_profiles(self, new_user_profiles: pd.DataFrame, event_id: str):
        if not new_user_profiles.empty:
            logging.info('\n\n\n\n\nNMM Preprocessor:::::::::::::::: Preparing Profile embeddings....')
            t1 = time()
            user_embedding = new_user_profiles.apply(self.profile_embedder.embed, axis=1)
            t2 = time()
            logging.info(f'\n\n\n\n\nNMM Preprocessor:::::::::::::::: Time taken for preparing profile embeddings: {t2 - t1:0.2f} s')
            new_user_profiles, atomic_files = self.entities_processor.preprocess(new_user_profiles, bulk_preprocessing=False)
            new_user_profiles['user_embedding'] = user_embedding
            atomic_files = self.user_profile_processor.update_user_profiles(new_user_profiles, atomic_files, event_id=event_id)

            atomic_files, category_updated = self.entities_processor.batch_update_categories(atomic_files)
            if category_updated:
                atomic_files = self.user_profile_processor.update_user_profiles(atomic_files.user_profiles, atomic_files, event_id=event_id)
            return atomic_files

    def update_bulk_user_profiles(self, new_user_profiles: pd.DataFrame, event_id: str = None):
        if not new_user_profiles.empty:
            logging.info('\n\n\n\n\nNMM Preprocessor:::::::::::::::: Preparing Profile embeddings....')
            t1 = time()
            user_embedding = new_user_profiles.apply(self.profile_embedder.embed, axis=1)
            t2 = time()
            logging.info(f'\n\n\n\n\nNMM Preprocessor:::::::::::::::: Time taken for preparing profile embeddings: {t2 - t1:0.2f} s')
            new_user_profiles, atomic_files = self.entities_processor.preprocess(new_user_profiles, bulk_preprocessing=True)
            new_user_profiles['user_embedding'] = user_embedding
            atomic_files = self.user_profile_processor.update_user_profiles(new_user_profiles, atomic_files, event_id=event_id)
            return atomic_files

    def update_interactions(self, interactions: list, event_id: str):
        if len(interactions) > 0:
            return self.interactions_processor.update_interactions(interactions, event_id=event_id)

    def update_bulk_interactions(self, interactions: list):
        if len(interactions) > 0:
            return self.interactions_processor.update_interactions(interactions, event_id=None)


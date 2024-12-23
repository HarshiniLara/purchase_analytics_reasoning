import logging

import numpy as np, pandas as pd, random, torch
from sentence_transformers import SentenceTransformer
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from ..utils.nmm_utils import NMM_Utils
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.utils.common_utils import Cosine_Similarity
logger = logging.getLogger("NMM :: Text Categorizer :::::")

class Text_Categorizer:

    def __init__(self):
        self.model = NMM_Utils.get_sentence_transformer_model(CONST.Text_Models.PARAPHRASE_MODEL)
        if self.model is None:
            logger.info(f"Model : {CONST.Text_Models.PARAPHRASE_MODEL} not found...")

    def __l1_clustering(self, text_column:pd.Series, column_name_prefix, threshold=0.8):
        values_lowecased = text_column
        unique_values = values_lowecased.unique().tolist()
        # desig_enum = enumerate(unique_values)

        value_embeddings = torch.tensor(self.model.encode([str(val) for val in unique_values]))
        similarity = Cosine_Similarity(value_embeddings, value_embeddings)
        similarity_threshold = threshold

        already_clustered_values = []
        clusters = {}
        for name, count in values_lowecased.value_counts().items():
            idx = unique_values.index(name)
            similarity_scores = similarity[idx]
            top_indexes = np.where(similarity_scores > similarity_threshold)[0]
            similar_values = []
            for j in top_indexes:
                dsg = unique_values[j]
                if dsg not in already_clustered_values:
                    similar_values.append(dsg)
            if len(similar_values) > 0:
                clusters[name] = similar_values
                already_clustered_values += similar_values

        final_clusters = {}
        for name in clusters:
            if len(clusters[name]) > 1:
                cluster_name = name if column_name_prefix is None else f"{column_name_prefix}_{len(final_clusters)}"
                final_clusters[cluster_name] = clusters[name]
        return final_clusters

    def __l2_clustering(self, clusters:dict, column_name_prefix, threshold=0.7):
        categories = list(clusters.keys())
        categories_embeddings = torch.tensor(self.model.encode([str(val) for val in categories]))
        categories_similarity = Cosine_Similarity(categories_embeddings, categories_embeddings)
        categories_similarity_threshold = threshold
        new_clusters = {}
        already_added_categories = []
        total_added = 0
        for one in categories:
            if one not in already_added_categories:
                idx = categories.index(one)
                similarity_scores = categories_similarity[idx]
                top_similar_categories = np.where(similarity_scores > categories_similarity_threshold)[0]
                for j in top_similar_categories:
                    category_name = one
                    if one == categories[j]:
                        if category_name not in new_clusters: new_clusters[category_name] = []
                        new_clusters[category_name] += clusters[one]
                        already_added_categories.append(one)
                        total_added += len(clusters[one])
                    elif one != categories[j] and categories[j] not in already_added_categories:
                        if category_name not in new_clusters: new_clusters[category_name] = []
                        new_clusters[category_name] += clusters[categories[j]]
                        already_added_categories.append(categories[j])
                        total_added += len(clusters[categories[j]])

        final_clusters = {}
        for name in new_clusters:
            if len(new_clusters[name]) > 1:
                cluster_name = name if column_name_prefix is None else f"{column_name_prefix}_{len(final_clusters)}"
                final_clusters[cluster_name] = clusters[name]

        return final_clusters

    def prepare_categories(self, text_column:pd.Series, column_name_prefix, threshold=0.8, l2_needed=False):
        categorised_column = self.__l1_clustering(text_column, column_name_prefix, threshold)
        if l2_needed:
            categorised_column = self.__l2_clustering(categorised_column, column_name_prefix, threshold)

        text_to_category_map = {}
        for c in categorised_column:
            for val in categorised_column[c]:
                text_to_category_map[val] = c
        return text_to_category_map

    # def define_a_category(self, target_text: str, text_to_category_map: dict, threshold=0.6):
    #     available_categories = list(text_to_category_map.keys())
    #     target_text_embedding = torch.tensor(self.model.encode([str(target_text)]))
    #     categories_embeddings = torch.tensor(self.model.encode([str(val) for val in available_categories]))
    #     similarity = Cosine_Similarity(target_text_embedding, categories_embeddings)[0]
    #     categories_similarity = sorted(list(zip(available_categories, similarity)), reverse=True, key=lambda x: x[1])
    #     target_category = categories_similarity[0][0] if categories_similarity[0][1] > threshold else None
    #     return text_to_category_map.get(target_category)

    def define_a_category(self, target_texts: pd.Series, text_to_category_map: dict, threshold=0.6):
        available_categories = list(text_to_category_map.keys())
        # Encode all target_texts in one go
        target_texts_embedding = torch.tensor(self.model.encode([str(val) for val in target_texts]))
        # Encode all available categories in one go
        categories_embeddings = torch.tensor(self.model.encode([str(val) for val in available_categories]))
        # Calculate cosine similarity matrix
        similarity_matrix = Cosine_Similarity(target_texts_embedding, categories_embeddings)
        # Get the index of the most similar category for each target text
        max_similarity_index = torch.argmax(similarity_matrix, dim=1)
        # Filter categories based on threshold
        max_similarity_values = torch.max(similarity_matrix, dim=1).values
        target_categories = [available_categories[index] if value > threshold else None for index, value in
                             zip(max_similarity_index, max_similarity_values)]
        # Map categories
        mapped_categories = [text_to_category_map.get(category) for category in target_categories]
        return pd.Series(mapped_categories)








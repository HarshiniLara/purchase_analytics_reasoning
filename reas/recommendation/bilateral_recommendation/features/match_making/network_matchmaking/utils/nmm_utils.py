import logging, json
import random
import threading

import torch
import torch.nn.init as init

from resources.handlers.zos.zosmanager import ZosManager
from resources.rabbitmq import Publisher
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.utils.common_utils import Cosine_Similarity
from .nmm_constants import Network_Matchmaking_Constants as CONST
from .nmm_config import NMM_CONFIG
from src.big_models.sentence_transformer_models import SentenceTransformerModels
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.models.dpkgnn.dpkgnn_constants \
    import Triplet_Labels as LABEL

import time

from resources.handlers.redis.redis_cache_util import RedisCacheUtil

class NMM_Utils:

    @staticmethod
    def get_sentence_transformer_model(model_name):
        preloaded_models = SentenceTransformerModels.get_preloaded_models()
        if model_name in preloaded_models:
            model = SentenceTransformerModels.get(model_name)
        else:
            # Try loading again
            SentenceTransformerModels(model_name)
            model = SentenceTransformerModels.get(model_name)
            if not model:
                # If still not available. Through exception
                raise Exception(f"Pretrained model - {model_name} not found.")
        return model



    @staticmethod
    def publish_message_to_consumer(queue_name, message):
        try:
            request_msg = json.dumps(message)
            if Publisher.publish(queue_name, request_msg):
                logging.info(
                    f"\n\n Message has been successfully published.\n The published message is  \n\n{request_msg}\n\n")
                return True
            else:
                logging.info(f"\n\n Message has not been successfully published")
        except Exception as e:
            logging.info(f"Exception while publishing message to queue :: {e}")

        return False

    @staticmethod
    def insert_random_positions(main_list, elements_to_insert):
        result_list = main_list[:]

        for element in elements_to_insert:
            random_index = random.randint(0, len(result_list))
            logging.info(f'\n\n\n\nrandom index: {random_index}')
            result_list.insert(random_index, element)

        return result_list

    @staticmethod
    def random_embedding(embedding_dim):
        embedding = torch.empty(1, embedding_dim)
        init.xavier_uniform_(embedding)
        return embedding[0]

    @staticmethod
    def prepare_entity_embeddings(entity, is_category_column=False):
        model = NMM_Utils.get_sentence_transformer_model(CONST.Text_Models.PARAPHRASE_MODEL)
        if is_category_column:
            sentence_embedding = NMM_Utils.random_embedding(embedding_dim=NMM_CONFIG.EMBED_DIM)
        else:
            sentence_embedding = model.encode(str(entity))
        reduced_embeddings = sentence_embedding[:NMM_CONFIG.EMBED_DIM]
        return reduced_embeddings

    @staticmethod
    def __remove_blacklisted_column_names(cols, threshold=0.6):
        model = NMM_Utils.get_sentence_transformer_model(CONST.Text_Models.PARAPHRASE_MODEL)
        black_listed_cols = torch.tensor(model.encode(CONST.BLACKLISTED_COLS))
        cols_ = torch.tensor(model.encode(cols))
        scores = Cosine_Similarity(cols_, black_listed_cols)
        selected_cols = [
                    col for ridx, col in enumerate(cols)
                    if not any([score >= threshold for score in scores[ridx]])
                    # If any of the col is similar to blacklisted columns
        ]
        return selected_cols

    @staticmethod
    def __extract_whitelisted_column_names(cols, threshold=0.8):
        model = NMM_Utils.get_sentence_transformer_model(CONST.Text_Models.PARAPHRASE_MODEL)
        white_listed_cols = torch.tensor(model.encode(CONST.WHITELISTED_COLS))
        cols_ = torch.tensor(model.encode(cols))
        scores = Cosine_Similarity(cols_, white_listed_cols)
        selected_cols = [
            col for ridx, col in enumerate(cols)
            if any([score >= threshold for score in scores[ridx]])
            # If any of the col is similar to whitelisted columns
        ]
        return selected_cols

    @staticmethod
    def filter_column_names(cols):
        total_cols = []
        total_cols.extend(NMM_Utils.__remove_blacklisted_column_names(cols))
        total_cols.extend(NMM_Utils.__extract_whitelisted_column_names(cols))
        return list(set(total_cols))

    @staticmethod
    def reverse_engineer_graph(data_loader, atomic_files):
        Adj_matrix = data_loader.A_in
        lookup_table_to_node_idx_mapping = data_loader.lookup_id_node_index_mappings
        lookup_table = atomic_files.lookup_table
        entity_table = atomic_files.entity_table

        logging.info("\n\n\nThe reverse engineered graph is : \n\n")
        lookup_ids = list(lookup_table_to_node_idx_mapping.keys())
        node_idxs = list(lookup_table_to_node_idx_mapping.values())
        triplets_reverse_engineered = []
        matrix = Adj_matrix.to_dense().numpy().tolist()
        for i, row in enumerate(matrix):
            head_id = lookup_ids[node_idxs.index(i)]
            head = lookup_table[head_id]
            if head in entity_table:
                head = entity_table[head]
            for j, col in enumerate(row):
                tail_id = lookup_ids[node_idxs.index(j)]
                tail = lookup_table[tail_id]
                if tail in entity_table:
                    tail = entity_table[tail]
                score = Adj_matrix[i][j]
                if score > 0:
                    triplets_reverse_engineered.append((head, tail, score))
                # logging.info(f"\nHead : {head} ::: Tail : {tail}")
        logging.info(f"{triplets_reverse_engineered}\n\n\n")

    @staticmethod
    def reverse_engineer_triplets_df(df, data_loader):
        lookup_table = data_loader.atomic_files.lookup_table
        entity_table = data_loader.atomic_files.entity_table
        x = df.copy()
        x['h'] = x['h'].map(lookup_table)
        x['t'] = x['t'].map(lookup_table).map(entity_table)
        x['neg_tail'] = x['neg_tail'].map(lookup_table).map(entity_table)
        rows = []
        for i, row in x.iterrows():
            rows.append(row.to_dict())
        logging.info(f"\n\n\nReverse engineered Triplets : \n\n{rows}\n\n")


    ########### Helper methods for accessing and updating ZOS objects.
    @staticmethod
    def get_live_events_object():
        live_events = ZosManager.get_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_LIVE_EVENTS)
        if live_events is None: live_events = {}
        return live_events

    @staticmethod
    def get_new_attendees_object(consumer=False):
        if consumer:
            new_attendees = ZosManager.get_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_NEW_ATTENDEES_CONSUMER)
        else:
            new_attendees = ZosManager.get_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_NEW_ATTENDEES)
        if new_attendees is None: new_attendees = {}
        return new_attendees

    @staticmethod
    def save_live_events_object(live_events):
        ZosManager.put_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_LIVE_EVENTS, data_obj=live_events, overwrite=True)
        logging.info('\n\n\n\nLive events saved.')

    @staticmethod
    def save_new_attendees_object(new_attendees, consumer=False):
        if consumer:
            ZosManager.put_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_NEW_ATTENDEES_CONSUMER, data_obj=new_attendees, overwrite=True)
        else:
            ZosManager.put_object(bucket_name=CONST.BUCKET_NAME, key_name=CONST.ZOS_NEW_ATTENDEES, data_obj=new_attendees, overwrite=True)
        logging.info('\n\n\n\nNew attendees saved.')

    @staticmethod
    def get_trained_users(key):
        trained_users = ZosManager.get_object(bucket_name=CONST.BUCKET_NAME, key_name=key)
        if trained_users is None: trained_users = {}
        logging.info(f'\n\n\nNMM_Utils:::::: getting trained users::: {len(trained_users)}')
        return trained_users

    @staticmethod
    def set_trained_users(key, trained_users):
        status = ZosManager.put_object(bucket_name=CONST.BUCKET_NAME, key_name=key, data_obj=trained_users, overwrite=True, ttl=NMM_CONFIG.ZOS_TEMPORARY_OBJECT_EXPIRY_THRESHOLD)
        logging.info(f'\n\n\nNMM_Utils:::::: setting trained users::: {len(trained_users)}')
        if not status:
            logging.info('\n\n\nException in setting trained users')
        return status

    @staticmethod
    def get_trained_triplet_counts(key):
        trained_triplet_counts = ZosManager.get_object(bucket_name=CONST.BUCKET_NAME, key_name=key)
        if trained_triplet_counts is None:
            trained_triplet_counts = {
                LABEL.Entity_to_Entity: 0,
                LABEL.User_to_Entity: 0,
                LABEL.Preference: 0,
                LABEL.INTERACTION: 0
            }
        logging.info(f'\n\n\nNMM_Utils:::::: getting trained triplet counts::: {trained_triplet_counts}')
        return trained_triplet_counts

    @staticmethod
    def set_trained_triplet_counts(key, trained_triplet_counts):
        status = ZosManager.put_object(bucket_name=CONST.BUCKET_NAME, key_name=key, data_obj=trained_triplet_counts, overwrite=True, ttl=NMM_CONFIG.ZOS_TEMPORARY_OBJECT_EXPIRY_THRESHOLD)
        logging.info(f'\n\n\nNMM_Utils:::::: setting trained triplet counts::: {trained_triplet_counts}')
        if not status:
            logging.info('\n\n\nException in setting trained triplet counts')
        return status
    #################


    ########### Helper methods for accessing and updating REDIS keys.
    @staticmethod
    def acquire_lock(key, timeout=1000, id_=None):
        lock_acquired = False
        t1 = time.time()
        while True:
            # Attempt to acquire the lock using SETNX
            lock_acquired = RedisCacheUtil.set_if_not_exists(key, 1, expiry_millis=5000)
            if lock_acquired:
                # Successfully acquired the lock
                logging.info(f'Lock acquired for {id_}')
                break
            t2 = time.time()
            if (t2 - t1) > timeout / 1000:
                # Timeout exceeded
                logging.info(f'\n\n\nwaited time:: {t2-t1}')
                logging.info(f'\n\nFailed to acquire lock for {id_} within timeout')
                break
            time.sleep(0.05)
        return lock_acquired

    @staticmethod
    def release_lock(key, id_):
        lock_released = RedisCacheUtil.delete_in_redis(key)
        logging.info(f'Lock released {lock_released} for {id_}')

    @staticmethod
    def get_live_event_redis_key(key):
        value = RedisCacheUtil.get_value_from_redis(key=key)
        if value is None: value = '0'
        logging.info(f'\n\n\nlive event redis key value:: {value}')
        return int(value)

    @staticmethod
    def set_live_event_redis_key(key, expiry=60*60):
        success = RedisCacheUtil.set_value_in_redis(key=key, value=1, expiry=expiry)
        if success:
            logging.info(f'\n\n\nLive event key {key} set')

    @staticmethod
    def get_training_status_redis_key(key):
        value = RedisCacheUtil.get_value_from_redis(key=key)
        if value is None: value = '0'
        logging.info(f'\n\n\ntraining status redis key value:: {value}')
        return int(value)

    @staticmethod
    def set_training_status_redis_key(key, value, expiry):
        success = RedisCacheUtil.set_value_in_redis(key=key, value=value, expiry=expiry)
        if success:
            logging.info(f'\n\n\ntraining status key {key} set to {value}')

    @staticmethod
    def update_and_get_preference_addition_count(key, value):
        current_count = RedisCacheUtil.get_value_from_redis(key=key)
        if current_count is None: current_count = '0'
        updated_count = int(current_count) + value
        success = RedisCacheUtil.set_value_in_redis(key=key, value=updated_count)
        if not success:
            logging.info(f'\n\n\nException while updating preference addition count for {key}')
        return updated_count

    @staticmethod
    def reset_preference_addition_count(key):
        success = RedisCacheUtil.set_value_in_redis(key=key, value=0)
        if not success:
            logging.info(f'\n\n\nException while resetting preference addition count for {key}')

    @staticmethod
    def update_and_get_preference_deletion_count(key, value):
        current_count = RedisCacheUtil.get_value_from_redis(key=key)
        if current_count is None: current_count = '0'
        updated_count = int(current_count) + value
        success = RedisCacheUtil.set_value_in_redis(key=key, value=updated_count)
        if not success:
            logging.info(f'\n\n\nException while updating preference deletion count for {key}')
        return updated_count

    @staticmethod
    def reset_preference_deletion_count(key):
        success = RedisCacheUtil.set_value_in_redis(key=key, value=0)
        if not success:
            logging.info(f'\n\n\nException while resetting preference deletion count for {key}')
    #################

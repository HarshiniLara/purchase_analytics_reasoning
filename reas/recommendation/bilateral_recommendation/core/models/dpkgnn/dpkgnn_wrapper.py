import random
from time import time
import logging
import pandas as pd
import torch
import torch.optim as optim

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.utils.log_helper import *
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.utils.metrics import *
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.utils.model_helper import *
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.loaders.loader_dpkgnn import DataLoaderDPKGNN
from ..dpkgnn.dpkgnn_model import DPKGNN
from ..dpkgnn.dpkgnn_config import DPKGNN_CONFIG
from ..dpkgnn.data_sampler_dpkgnn import DataSamplerDPKGNN
from ..dpkgnn.dpkgnn_constants import Triplet_Labels as LABEL, Training_Mode

class DPKGNN_wrapper:

    data = None

    def __init__(self, model_config:DPKGNN_CONFIG):
        # random.seed(model_config.SEED)
        # np.random.seed(model_config.SEED)
        # torch.manual_seed(model_config.SEED)
        # torch.cuda.manual_seed_all(model_config.SEED)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_config: DPKGNN_CONFIG = model_config

    def __train_cf_batch(self, batch, data_loader, model, cf_optimizer, data_sampler:DataSamplerDPKGNN):
        batch_size = data_loader.cf_batch_size
        r_loss_ids, cf_loss_ids = data_sampler.get_cf_batch_data(data_loader, batch_size)
        # Forward pass
        cf_batch_loss = model(r_loss_ids, cf_loss_ids, mode=Training_Mode.CF)
        # Backward pass
        cf_batch_loss.backward()
        cf_optimizer.step()
        cf_optimizer.zero_grad()
        return cf_batch_loss

    def __train_triplets_batch(self, triplets_type, batch_size, data_loader:DataLoaderDPKGNN, model, kg_optimizer, data_sampler: DataSamplerDPKGNN, mpass_needed):
        if triplets_type == LABEL.Entity_to_Entity or triplets_type == LABEL.User_to_Entity:
            batch_head, batch_relation, batch_pos_tail, batch_neg_tail = data_sampler.get_kg_batch_data(data_loader, batch_size, triplets_type)
            training_mode = Training_Mode.KG
        elif triplets_type == LABEL.Preference:
            batch_head, batch_relation, batch_pos_tail, batch_neg_tail = data_sampler.get_explicit_pref_batch_data(data_loader, batch_size)
            training_mode = Training_Mode.PREF
        else:
            raise Exception(f"Unknown Training Type : {triplets_type}.")

        batch_head = batch_head.to(self.device)
        batch_relation = batch_relation.to(self.device)
        batch_pos_tail = batch_pos_tail.to(self.device)
        batch_neg_tail = batch_neg_tail.to(self.device)
        # Forward pass
        kg_batch_loss = model(batch_head, batch_relation, batch_pos_tail, batch_neg_tail, triplets_type, mpass_needed, mode=training_mode)
        # Backward pass
        kg_batch_loss.backward()
        kg_optimizer.step()
        kg_optimizer.zero_grad()
        return kg_batch_loss

    # def __update_attention(self, data, model, kg_mode):
    #     if kg_mode == LABEL.Entity_to_Entity:
    #         h_list = data.h_list.to(self.device)
    #         t_list = data.t_list.to(self.device)
    #         r_list = data.r_list.to(self.device)
    #     elif kg_mode == LABEL.User_to_Entity:
    #         h_list = data.h_userkg_list.to(self.device)
    #         t_list = data.t_userkg_list.to(self.device)
    #         r_list = data.r_userkg_list.to(self.device)
    #     else:
    #         raise Exception(f"Wrong kg mode : {kg_mode}")
    #     relations = [data.remap_id(r) for r in list(data.laplacian_dict.keys())]
    #     model(h_list, t_list, r_list, relations, kg_mode, mode='update_att')


    def train(self, training_mode, data_loader: DataLoaderDPKGNN, data_sampler: DataSamplerDPKGNN, model=None, pretrained_embeddings: tuple = (None, None), fine_tune=False):
        logging.info("Training Started...")

        # Initialisation
        train_kg = False
        train_users_kg = False
        train_pref = False
        train_cf = False
        # initialize metrics
        Ks = self.model_config.Ks
        epoch_list = []
        metrics_list = {k: {'precision': [], 'recall': [], 'ndcg': []} for k in Ks}


        # Update flags
        if training_mode == Training_Mode.KG:
            train_kg = True
        elif training_mode == Training_Mode.USER_KG:
            train_kg = True
            train_users_kg = True
        elif training_mode == Training_Mode.PREF:
            train_pref = True
        elif training_mode == Training_Mode.CF:
            train_cf = True

        # construct model
        logging.info("Constructing Model...")
        model_new_instance = DPKGNN(
                                    config=self.model_config,
                                    data_loader=data_loader,
                                    pretrained_embeddings=pretrained_embeddings
        )
        if model and (model_new_instance.n_user_entities == model.n_user_entities):
            model_new_instance.load_state_dict(model.state_dict())
        model = model_new_instance
        model.to(self.device)


        # construct optimizer
        lr_kg = self.model_config.LEARNING_RATE_KG if not fine_tune else self.model_config.LEARNING_RATE_FINETUNING
        lr_pref = self.model_config.LEARNING_RATE_PREF if not fine_tune else self.model_config.LEARNING_RATE_FINETUNING
        lr_cf = self.model_config.LEARNING_RATE_CF if not fine_tune else self.model_config.LEARNING_RATE_FINETUNING

        kg_optimizer = optim.Adam(model.parameters(), lr=lr_kg)
        user_kg_optimizer = optim.Adam(model.parameters(), lr=lr_kg)
        pref_optimizer = optim.Adam(model.parameters(), lr=lr_pref)
        cf_optimizer = optim.Adam(model.parameters(), lr=lr_cf)


        # Freezing layers
        if self.model_config.TRANSFER_LEARNING == '3':
            n_layers_to_freeze = int(self.model_config.LAYERS_TO_FREEZE)
            model.freeze_layers(n_layers_to_freeze)
        else:
            # Freezing entities or users embeds
            model.relation_embed.weight.requires_grad = True
            if train_kg:
                model.entity_embed.weight.requires_grad = True
                model.user_embed.weight.requires_grad = False
            elif train_users_kg:
                model.entity_embed.weight.requires_grad = False
                model.user_embed.weight.requires_grad = True
            elif train_cf or train_pref:
                model.entity_embed.weight.requires_grad = False
                model.user_embed.weight.requires_grad = True

            # model.relation_embed.weight.requires_grad = True
            # model.entity_embed.weight.requires_grad = True
            # model.user_embed.weight.requires_grad = True


            # if train_kg and not (train_cf or train_users_kg):
            #     model.entity_embed.weight.requires_grad = True
            #     model.user_embed.weight.requires_grad = False
            # elif train_cf or train_users_kg:
            #     for name, param in model.named_parameters():
            #         if name in ['user_embed.weight', 'entity_embed.weight', 'relation_embed.weight']:
            #             param.requires_grad = True

        # train model
        epochs = self.model_config.N_EPOCH_CF if train_cf else self.model_config.N_EPOCH_KG
        for epoch in range(1, epochs + 1):
            logging.info(f"Model epoch {epoch}")
            model.train()

            ######### Training : KG #########
            if train_kg:
                time1 = time()

                kg_total_loss = 0
                triplets_type = LABEL.Entity_to_Entity
                n_kg_train = data_sampler.get_triplets_count(triplets_type)
                n_kg_batch_size = data_loader.kg_batch_size
                if train_users_kg:
                    triplets_type = LABEL.User_to_Entity
                    n_kg_train = data_sampler.get_triplets_count(triplets_type)
                    n_kg_batch_size = data_loader.user_kg_batch_size
                n_kg_batch = n_kg_train // n_kg_batch_size + 1

                # logging.info(f"\n\n\nKG triplets count : {n_kg_train} \t kg_batch_size : {n_kg_batch_size}\n\n\n")
                if fine_tune or n_kg_batch < 10:
                    n_kg_batch = 10
                for iter_ in range(1, n_kg_batch + 1):
                    time2 = time()

                    optimiser = kg_optimizer if triplets_type == LABEL.Entity_to_Entity else user_kg_optimizer
                    if fine_tune: mpass_needed = True
                    else: mpass_needed = (iter_ % self.model_config.N_ITR_TO_MPASS == 0)
                    kg_batch_loss = self.__train_triplets_batch(triplets_type, n_kg_batch_size, data_loader, model, optimiser, data_sampler, mpass_needed=mpass_needed)
                    kg_total_loss += kg_batch_loss.item()

                    # if (iter_ % self.model_config.PRINT_EVERY) == 0:
                    #     logging.info(
                    #         'KG Training: Epoch {:04d} Iter {:04d} / {:04d} | Time {:.3f}s | Iter Loss {:.6f} | Iter Mean Loss {:.6f}'.format(
                    #             epoch, iter_, n_kg_batch, time() - time2, kg_batch_loss.item(), kg_total_loss / iter_))
                # logging.info(
                #     'KG Training: Epoch {:04d} Total Iter {:04d} | Total Time {:.1f}s | Iter Mean Loss {:.6f}'.format(epoch,n_kg_batch,time() - time1,kg_total_loss / n_kg_batch))

            ######### Training : Preference #########
            if train_pref:
                time1 = time()

                pref_total_loss = 0
                n_pref_train = data_sampler.get_triplets_count(LABEL.Preference)
                n_pref_batch_size = data_loader.pref_batch_size
                n_pref_batch = n_pref_train // n_pref_batch_size + 1
                if fine_tune and n_pref_batch < 10:
                    n_pref_batch = 10

                for iter_ in range(1, n_pref_batch + 1):
                    time2 = time()
                    triplets_type = LABEL.Preference
                    if fine_tune:
                        mpass_needed = True
                    else:
                        mpass_needed = (iter_ % self.model_config.N_ITR_TO_MPASS == 0)
                    pref_batch_loss = self.__train_triplets_batch(triplets_type, n_pref_batch_size, data_loader, model, pref_optimizer, data_sampler, mpass_needed=mpass_needed)
                    pref_total_loss += pref_batch_loss.item()
                    # if (iter_ % self.model_config.PRINT_EVERY) == 0:
                    #     logging.info(
                    #         'Preference Training: Epoch {:04d} Iter {:04d} / {:04d} | Time {:.3f}s | Iter Loss {:.6f} | Iter Mean Loss {:.6f}'.format(
                    #             epoch, iter_, n_pref_batch, time() - time2, pref_batch_loss.item(), pref_total_loss / iter_))
                logging.info(
                    'Preference Training: Epoch {:04d} Total Iter {:04d} | Total Time {:.1f}s | Iter Mean Loss {:.6f}'.format(
                        epoch, n_pref_batch, time() - time1, pref_total_loss / n_pref_batch))

            ######### Training : CF #########
            if train_cf:
                time3 = time()

                cf_total_loss = 0
                n_cf_batch = data_loader.n_cf_train // data_loader.cf_batch_size + 1
                if fine_tune and n_cf_batch < 10:
                    n_cf_batch = 10

                for iter_ in range(1, n_cf_batch + 1):
                    time4 = time()
                    cf_batch_loss = self.__train_cf_batch(iter_, data_loader, model, cf_optimizer, data_sampler)
                    cf_total_loss += cf_batch_loss.item()
                    # if (iter_ % self.model_config.PRINT_EVERY) == 0:
                    #     logging.info('CF Training: Epoch {:04d} Iter {:04d} / {:04d} | Time {:.1f}s | Iter Loss {:.6f} | Iter Mean Loss {:.6f}'.format(epoch, iter_, n_cf_batch, time() - time4, cf_batch_loss.item(), cf_total_loss / iter_))
                logging.info('CF Training: Epoch {:04d} Total Iter {:04d} | Total Time {:.1f}s | Iter Mean Loss {:.6f}'.format(epoch,n_cf_batch,time() - time3, cf_total_loss / n_cf_batch))

            ######### Model evaluation and Saving ##########
            if train_cf and ((epoch % self.model_config.EVALUATE_EVERY) == 0 or epoch == epochs):
                epoch_list.append(epoch)

        ####### Accumulate metrics #######
        if train_cf:
            metrics_df = [epoch_list]
            metrics_cols = ['epoch_idx']
            for k in Ks:
                for m in ['precision', 'recall', 'ndcg']:
                    metrics_df.append(metrics_list[k][m])
                    metrics_cols.append('{}@{}'.format(m, k))
            metrics_df = pd.DataFrame(metrics_df).transpose()
            metrics_df.columns = metrics_cols
        logging.info("Training Completed successfully...")
        return model

    def evaluate(self, model, Ks, device, is_prediction=False, test_user_id=None, test_item_id=None):
        model.eval()
        test_batch_size = 1000

        user_ids_active, user_ids_passive = test_user_id
        item_ids_active, item_ids_passive = test_item_id

        user_ids_batches = [user_ids_active[i: i + test_batch_size] for i in range(0, len(user_ids_active), test_batch_size)]
        user_ids_batches = [torch.LongTensor(d) for d in user_ids_batches]
        item_ids_passive = torch.LongTensor(item_ids_passive)

        cf_scores = []
        metric_names = ['precision', 'recall', 'ndcg']
        metrics_dict = {k: {m: [] for m in metric_names} for k in Ks} if not is_prediction else {}

        for batch_user_ids in user_ids_batches:
            with torch.no_grad():
                batch_scores = model(test_user_id, test_item_id, mode=Training_Mode.PRED)     # (n_batch_users, n_items)
            batch_scores = batch_scores.cpu()
            cf_scores.append(batch_scores.numpy())

        cf_scores = np.concatenate(cf_scores, axis=0)
        return cf_scores, metrics_dict, (test_user_id, test_item_id)

    def predict(self, target_user_ids, recommendable_user_ids, model):
        Ks = self.model_config.Ks
        scores, metrics_dict, ids = self.evaluate(model, Ks, self.device, is_prediction=True, test_user_id=target_user_ids, test_item_id=recommendable_user_ids)
        return scores, metrics_dict, ids

    def explain(self, model:DPKGNN,
                target_user_active_id:int, target_user_passive_id:int,
                recommended_users_active_ids:list, recommended_users_passive_ids:list,
                top_k=3
    ):
        n_entities = model.n_entities
        target_user_ids = [target_user_active_id - n_entities, target_user_passive_id - n_entities]
        recommended_ids = [i - n_entities for i in recommended_users_active_ids] + [i - n_entities for i in recommended_users_passive_ids]
        entity_remap_ids = list(range(model.n_entities))

        entity_embeds, user_embeds = model.get_embeddings()
        logging.info(f"\n\n\nEmbeddings ::: \n\nEntity : {entity_embeds.shape}\n\nUsers : {user_embeds.shape}\n\n")
        user_embeddings = user_embeds[target_user_ids + recommended_ids]
        entity_embeddings = entity_embeds[entity_remap_ids]

        from sklearn.metrics.pairwise import cosine_similarity
        scores = cosine_similarity(user_embeddings.numpy(), entity_embeddings.numpy())

        # scores break-ups
        target_user_active_score = torch.tensor(scores[0])
        target_user_passive_score = torch.tensor(scores[1])
        recommended_users_active_scores = torch.tensor(scores[2 : len(recommended_users_active_ids)+2])
        recommended_users_passive_scores = torch.tensor(scores[len(recommended_users_active_ids)+2 :])

        explainer = {}
        for idx in range(len(recommended_users_active_ids)):
            active_preference_scores = model.UTILS.Harmonic_Mean(
                a=target_user_active_score,
                b=recommended_users_passive_scores[idx]
            )
            passive_preference_scores = model.UTILS.Harmonic_Mean(
                a=target_user_passive_score,
                b=recommended_users_active_scores[idx]
            )
            reciprocal_preference_scores = model.UTILS.Harmonic_Mean(
                a=torch.tensor(active_preference_scores),
                b=torch.tensor(passive_preference_scores)
            )

            active_preferences = model.UTILS.sort_ids_by_scores(entity_remap_ids, active_preference_scores)
            passive_preferences = model.UTILS.sort_ids_by_scores(entity_remap_ids, passive_preference_scores)
            reciprocal_preferences = model.UTILS.sort_ids_by_scores(entity_remap_ids, reciprocal_preference_scores)

            explainer[recommended_users_active_ids[idx]] = {
                'active_preference' : list(active_preferences.keys())[:top_k],
                'passive_preference' : list(passive_preferences.keys())[:top_k],
                'reciprocal_preference' : list(reciprocal_preferences.keys())[:top_k]
            }

        return explainer














        # explainer_scores = model.UTILS.cosine_similarity(user_embeds, entity_embeds)

    #
    # def update_model(self, mode, loader_aug:DataLoaderDPKGNN, model_aug:DPKGNN, loader_sub:DataLoaderDPKGNN, data_sampler_sub=None, prediction=False):
    #     """
    #         mode - "KG", "User_KG", "User_CF"
    #         loader_aug - Loader to be augmented with new nodes
    #         model_aug - Model to be augmented with new nodes
    #         loader_sub - Loader with information for new nodes loaded
    #         loader_augmentation - Whether to append(augment) new nodes in the end or user/entity lists
    #
    #         Steps:
    #             1. Augmentation - Loader, Model
    #             2. Cloning - Model
    #             3. SubGraph Extraction - Model
    #             4. FineTuning - Model
    #             5. Aggregation - Model
    #     """
    #     logging.info("\n\nNMM :::::::: Model Custom Finetune\n\n")
    #
    #     # Augmentation - Expanding to accommodate new nodes
    #     logging.info("\n\nNMM :::::::: Augmentation\n\n")
    #     if prediction or True:   # Loader_sub is not up-to-date and so, the main_loader has to be updated with the new nodes
    #         loader_aug.augment(loader_sub)
    #     model_aug.augment(loader_aug)
    #
    #     # Model Cloning and SubGraph Extraction
    #     logging.info("\n\nNMM :::::::: Model Cloning and SubGraph Extraction\n\n")
    #     model_sub: DPKGNN = model_aug.clone().sub_graph(loader_sub)
    #
    #     # Fine-Tuning
    #     logging.info("\n\nNMM :::::::: Fine-Tuning\n\n")
    #     try:
    #         model_sub = self.train(mode, model=model_sub, data_loader=loader_sub, data_sampler=data_sampler_sub, fine_tune=True)
    #     except Exception as e:
    #         logging.exception(f"\n\n::::::: NMM Exception {e}\n\n")
    #
    #     logging.info("\n\nNMM :::::::: after model trained\n\n")
    #
    #     # Aggregation
    #     logging.info("\n\nNMM :::::::: Aggregation\n\n")
    #     model_aug.join(model_sub)
    #
    #     logging.info("\n\nNMM :::::::: after model update\n\n")
    #
    #     # return
    #     return loader_aug, model_aug













import logging
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .dpkgnn_config import DPKGNN_CONFIG
from .dpkgnn_constants import Training_Mode, Triplet_Labels as LABEL
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.loaders.loader_dpkgnn import DataLoaderDPKGNN
from .dpkgnn_utils import DPKGNN_Utils
import time
# from pandas._libs.window.aggregations import interpolation_types

def _L2_loss_mean(x):
    return torch.mean(torch.sum(torch.pow(x, 2), dim=1, keepdim=False) / 2.)


class Aggregator(nn.Module):

    def __init__(self, in_dim, out_dim, dropout, aggregator_type):
        super(Aggregator, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dropout = dropout
        self.aggregator_type = aggregator_type

        self.message_dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU()

        self.linear = nn.Linear(self.in_dim, self.out_dim)  # W in Equation (6)
        if self.aggregator_type == 'gcn':
            nn.init.xavier_uniform_(self.linear.weight)

        elif self.aggregator_type == 'graphsage':
            self.linear = nn.Linear(self.in_dim * 2, self.out_dim)  # W in Equation (7)
            nn.init.xavier_uniform_(self.linear.weight)

        elif self.aggregator_type == 'bi-interaction':
            self.linear1 = nn.Linear(self.in_dim, self.out_dim)  # W1 in Equation (8)
            self.linear2 = nn.Linear(self.in_dim, self.out_dim)  # W2 in Equation (8)
            nn.init.xavier_uniform_(self.linear1.weight)
            nn.init.xavier_uniform_(self.linear2.weight)

        else:
            raise NotImplementedError

    def forward(self, ego_embeddings, A_in):
        """
        ego_embeddings:  (n_entities + n_users, in_dim)
        A_in:            (n_entities + n_user, n_entities + n_user), torch.sparse.FloatTensor
        """
        # Equation (3)
        side_embeddings = torch.matmul(A_in, ego_embeddings)

        if self.aggregator_type == 'gcn':
            # Equation (6) & (9)
            embeddings = ego_embeddings + side_embeddings
            embeddings = self.activation(self.linear(embeddings))

        elif self.aggregator_type == 'graphsage':
            # Equation (7) & (9)
            embeddings = torch.cat([ego_embeddings, side_embeddings], dim=1)
            embeddings = self.activation(self.linear(embeddings))

        elif self.aggregator_type == 'bi-interaction':
            # Equation (8) & (9)
            sum_embeddings = self.activation(self.linear1(ego_embeddings + side_embeddings))
            bi_embeddings = self.activation(self.linear2(ego_embeddings * side_embeddings))
            embeddings = bi_embeddings + sum_embeddings

        embeddings = self.message_dropout(embeddings)  # (n_users + n_entities, out_dim)
        return embeddings


class DPKGNN(nn.Module):
    UTILS = DPKGNN_Utils

    def __init__(self, config: DPKGNN_CONFIG, data_loader: DataLoaderDPKGNN, pretrained_embeddings: tuple = (None, None)):

        super(DPKGNN, self).__init__()
        self.config = config
        # n_users, n_entities, n_relations, user_entity_mappings, A_in = data_loader.n_users, data_loader.n_entities, , data_loader.lookup_id_node_index_mappings,
        self.n_users = data_loader.n_users
        self.n_relations = data_loader.n_relations
        self.n_entities = data_loader.n_entities
        self.n_user_entities = data_loader.n_entities + data_loader.n_users
        A_in = data_loader.A_in
        user_entity_mappings = data_loader.lookup_id_node_index_mappings
        self.lookup_id_to_entity_user_index_mappings = user_entity_mappings
        self.node_index_to_user_index_mapping = {idx: idx-data_loader.n_entities for idx in list(user_entity_mappings.values())[data_loader.n_entities:]}
        self.node_index_to_entity_index_mapping = {idx: idx for idx in list(user_entity_mappings.values())[:data_loader.n_entities]}
        self.entities_pretrained_embed, self.users_pretrained_embed = pretrained_embeddings

        self.embed_dim = config.EMBED_DIM
        self.relation_dim = config.RELATION_DIM
        self.aggregation_type = config.AGG_TYPE
        self.conv_dim_list = [config.EMBED_DIM] + config.CONV_DIM_LIST
        self.mess_dropout = config.MESS_DROPOUT
        self.n_layers = len(config.CONV_DIM_LIST)
        self.kg_l2loss_lambda = config.KG_L2LOSS_LAMBDA
        self.cf_l2loss_lambda = config.CF_L2LOSS_LAMBDA
        self.node_interpolation_constant = config.NODE_INTERPOLATION_CONSTANT

        self.user_embed = nn.Embedding(self.n_users, self.embed_dim)
        self.entity_embed = nn.Embedding(self.n_entities, self.embed_dim)
        self.relation_embed = nn.Embedding(self.n_relations, self.relation_dim)
        self.trans_M = nn.Parameter(torch.Tensor(self.n_relations, self.embed_dim, self.relation_dim))
        self.new_embed = nn.Embedding(0, self.embed_dim)
        self.new_relations = nn.Embedding(0, self.embed_dim)

        self.A_in = nn.Parameter(torch.sparse.FloatTensor(self.n_user_entities, self.n_user_entities))
        self.aggregator_layers = nn.ModuleList()
        for k in range(self.n_layers): self.aggregator_layers.append(
            Aggregator(self.conv_dim_list[k], self.conv_dim_list[k + 1], self.mess_dropout[k], self.aggregation_type))

        self.user_embeds_message_passed = None
        self.entity_embeds_message_passed = None
        self.new_embeds_message_passed = None

        # For fine-tuning new triplets for nodes
        self.modified_user_node_indices = []
        self.modified_entity_node_indices = []
        self.modified_new_node_indices = []

        # Initialising embeddings

        if self.entities_pretrained_embed is not None:self.entity_embed.weight.data.copy_(self.entities_pretrained_embed)
        else:nn.init.kaiming_uniform_(self.entity_embed.weight, mode='fan_in', nonlinearity='relu')

        if self.users_pretrained_embed is not None:self.user_embed.weight.data.copy_(self.users_pretrained_embed)
        else:nn.init.kaiming_uniform_(self.user_embed.weight, mode='fan_in', nonlinearity='relu')

        nn.init.xavier_uniform_(self.relation_embed.weight)
        nn.init.xavier_uniform_(self.trans_M)

        if A_in is not None: self.A_in.data = A_in
        self.A_in.requires_grad = False



    def message_passing(self):
        entity_user_embed = torch.cat((self.entity_embed.weight, self.user_embed.weight, self.new_embed.weight), dim=0)
        ego_embed = entity_user_embed
        all_entity_embed = [self.entity_embed.weight]
        all_user_embed = [self.user_embed.weight]
        all_new_embed = [self.new_embed.weight]

        for idx, layer in enumerate(self.aggregator_layers):
            ego_embed = layer(ego_embed, self.A_in)
            norm_embed = F.normalize(ego_embed, p=2, dim=1)
            # check
            entity_embeds = norm_embed[:self.n_entities]
            user_embeds = norm_embed[self.n_entities:self.n_entities+self.n_users]
            new_embeds = norm_embed[self.n_entities+self.n_users:]
            all_entity_embed.append(entity_embeds)
            all_user_embed.append(user_embeds)
            all_new_embed.append(new_embeds)

        # Equation (11)
        all_entity_embed = torch.cat(all_entity_embed, dim=1)  # (n_entities, concat_dim)
        all_user_embed = torch.cat(all_user_embed, dim=1)  # (n_users, concat_dim)
        all_new_embed = torch.cat(all_new_embed, dim=1)  # (n_new_nodes, concat_dim)

        self.entity_embeds_message_passed = all_entity_embed.detach()
        self.user_embeds_message_passed = all_user_embed.detach()
        self.new_embeds_message_passed = all_new_embed.detach()

        return all_entity_embed, all_user_embed

    def augment(self, data_loader_updated):
        # All the instructions are interlinked. So modification is complicated
        # Extend & Init Model Params for new nodes
        self.n_users = data_loader_updated.n_users
        self.n_entities = data_loader_updated.n_entities
        self.n_relations = data_loader_updated.n_relations
        if self.n_user_entities < data_loader_updated.n_entities_users:
            diff = data_loader_updated.n_entities_users - self.n_user_entities
            self.new_embed = nn.Embedding(diff, self.embed_dim)
            nn.init.kaiming_uniform_(self.new_embed.weight, mode='fan_in', nonlinearity='relu')
        if self.n_relations < data_loader_updated.n_relations:
            diff = data_loader_updated.n_relations - self.n_relations
            self.new_relations = nn.Embedding(diff, self.embed_dim)
            nn.init.kaiming_uniform_(self.new_relations.weight, mode='fan_in', nonlinearity='relu')
        self.lookup_id_to_entity_user_index_mappings = data_loader_updated.lookup_id_node_index_mappings
        self.A_in.data = data_loader_updated.A_in



    def get_entity_embeddings(self, ids):
        if len(ids):
            all_entity_embeds, all_user_embeds = self.message_passing()
            ego_embeddings = all_entity_embeds[torch.tensor(ids)]
            return ego_embeddings
        else:
            return torch.tensor([])

    def get_user_embeddings(self, ids):
        if len(ids):
            all_entity_embeds, all_user_embeds = self.message_passing()
            ego_embeddings = all_user_embeds[torch.tensor(ids)]
            return ego_embeddings
        else:
            return torch.tensor([])

    def freeze_layers(self, n):
        for idx, layer in enumerate(self.aggregator_layers):
            if idx < n:
                print(f"Freezing layer - {idx + 1}")
                for param in layer.parameters():
                    param.requires_grad = False

    def calc_reciprocal_loss(self, all_user_embed, r_loss_ids):
        user_mch_ids, item_mch_ids, user_itr_ids, item_itr_ids = r_loss_ids
        id_i_a, id_i_p = user_mch_ids
        id_j_a, id_j_p = item_mch_ids
        id_i_1_a, id_i_1_p = user_itr_ids
        id_j_1_a, id_j_1_p = item_itr_ids

        # Index_Correction - Entity_User_embed scale to User_embed scale
        id_i_a = id_i_a - self.n_entities
        id_i_p = id_i_p - self.n_entities
        id_j_a = id_j_a - self.n_entities
        id_j_p = id_j_p - self.n_entities
        id_i_1_a = id_i_1_a - self.n_entities
        id_i_1_p = id_i_1_p - self.n_entities
        id_j_1_a = id_j_1_a - self.n_entities
        id_j_1_p = id_j_1_p - self.n_entities

        # logging.info(f'\n\n\n\n\n\nid_i_a: {id_i_a}, id_i_p: {id_i_p}')
        # logging.info(f'\n\n\n\n\n\nid_j_a: {id_j_a}, id_j_p: {id_j_p}')
        # logging.info(f'\n\n\n\n\n\nid_i_1_a: {id_i_1_a}, id_i_1_p: {id_i_1_p}')
        # logging.info(f'\n\n\n\n\n\nid_j_1_a: {id_j_1_a}, id_j_1_p: {id_j_1_p}')
        # logging.info(f'\n\n\n\n\n\n number of entities {self.n_entities}')

        # i
        i_a = all_user_embed[id_i_a]
        i_p = all_user_embed[id_i_p]

        # j
        j_a = all_user_embed[id_j_a]
        j_p = all_user_embed[id_j_p]

        # i'
        i_1_a = all_user_embed[id_i_1_a]
        i_1_p = all_user_embed[id_i_1_p]

        # j'
        j_1_a = all_user_embed[id_j_1_a]
        j_1_p = all_user_embed[id_j_1_p]

        # Y_ij
        r_pos = torch.mul(i_a, j_p).sum(dim=1)
        s_pos = torch.mul(i_p, j_a).sum(dim=1)
        Y_i_j = r_pos / 2 + s_pos / 2

        # Y_ij`
        r_neg1 = torch.mul(i_a, j_1_p).sum(dim=1)
        s_neg1 = torch.mul(i_p, j_1_a).sum(dim=1)
        Y_i_j_1 = r_neg1 / 2 + s_neg1 / 2

        # Y_i`j
        r_neg2 = torch.mul(i_1_a, j_p).sum(dim=1)
        s_neg2 = torch.mul(i_1_p, j_a).sum(dim=1)
        Y_i_1_j = r_neg2 / 2 + s_neg2 / 2

        pos_score = 2 * Y_i_j
        neg_score = Y_i_j_1 + Y_i_1_j

        # BPR loss ----> Equation
        loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()  # loss = -torch.log(torch.sigmoid(Y_i_j - Y_i_j_1 / 2 - Y_i_1_j / 2)).mean()

        return loss

    def calc_node_loss(self, all_embeddings, index, data_sampler):
        D = data_sampler
        i_a = all_embeddings[D.get_active(index)]
        i_p = all_embeddings[D.get_passive(index)]

        shape = len(i_a)

        # InfoNCE loss
        i_e_a = F.normalize(i_a, dim=1)
        i_e_p = F.normalize(i_p, dim=1)
        similarity_matrix = torch.matmul(i_e_a, i_e_p.T)

        mask = torch.eye(shape, dtype=torch.bool)

        positives = similarity_matrix[mask].view(shape, -1)
        negatives = similarity_matrix[~mask].view(shape, -1)

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long)
        self.temperature = 0.8
        logits = logits / self.temperature

        mm = nn.CrossEntropyLoss()

        loss = 0.05 * mm(logits, labels)

        return loss

    def calc_cf_loss(self, all_user_embed, cf_loss_ids):
        """
        user_ids:       (cf_batch_size)
        item_pos_ids:   (cf_batch_size)
        item_neg_ids:   (cf_batch_size)
        """

        user_ids, item_pos_ids, item_neg_ids = cf_loss_ids
        user_ids_list = user_ids[0]
        item_pos_ids_list = item_pos_ids[1]
        item_neg_ids_list = item_neg_ids[1]

        # Index_Correction - Entity_User_embed scale to User_embed scale
        user_ids_list = user_ids_list - self.n_entities
        item_pos_ids_list = item_pos_ids_list - self.n_entities
        item_neg_ids_list = item_neg_ids_list - self.n_entities


        user_embed = all_user_embed[user_ids_list]  # (cf_batch_size, concat_dim)
        item_pos_embed = all_user_embed[item_pos_ids_list]  # (cf_batch_size, concat_dim)
        item_neg_embed = all_user_embed[item_neg_ids_list]  # (cf_batch_size, concat_dim)

        # Equation (12)
        pos_score = torch.sum(user_embed * item_pos_embed, dim=1)  # (cf_batch_size)
        neg_score = torch.sum(user_embed * item_neg_embed, dim=1)  # (cf_batch_size)

        # Equation (13)
        # cf_loss = F.softplus(neg_score - pos_score)
        cf_loss = (-1.0) * F.logsigmoid(pos_score - neg_score)
        cf_loss = torch.mean(cf_loss)

        l2_loss = _L2_loss_mean(user_embed) + _L2_loss_mean(item_pos_embed) + _L2_loss_mean(item_neg_embed)
        loss = cf_loss + self.cf_l2loss_lambda * l2_loss
        return loss

    def calc_total_cf_loss(self, r_loss_ids, cf_loss_ids):
        all_entity_embed, all_user_embed = self.message_passing()

        reciprocal_loss = self.calc_reciprocal_loss(all_user_embed, r_loss_ids)
        cf_loss = self.calc_cf_loss(all_user_embed, cf_loss_ids)
        # node_loss = self.calc_node_loss(all_user_embed, user_ids, data_sampler)
        # user_kg_loss = self.calc_kg_loss(kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail, kg_training_alone=False)

        total_loss = 10 * reciprocal_loss + 5 * cf_loss
        # total_loss = (3 * reciprocal_loss) + (3 * node_loss) + (2 * cf_loss) + ()
        # total_loss = 3 * reciprocal_loss + node_loss + cf_loss + 5 * user_kg_loss
        # total_loss = reciprocal_loss +  cf_loss
        return total_loss

    def calc_kg_graph_contrastive_loss(self, h, pos_t, neg_t, temperature=0.8):
        '''
            L(v_i, v_p, v_n) = - log[
                                        exp(sim(v_i, v_p) / τ) /
                                        ( exp(sim(v_i, v_p) / τ)  + Σ exp(sim(v_i, v_n) / τ) )
                                    ]
        '''


        h_sim_pos_t = F.relu(torch.mul(h, pos_t))
        h_sim_neg_t = F.relu(torch.mul(h, neg_t))

        a = torch.exp(h_sim_pos_t / temperature)
        b = torch.exp(h_sim_neg_t / temperature)
        c = a / (a + torch.sum(b))

        gc_loss = -torch.log(c).mean()

        return gc_loss

    def calc_kg_contrastive_loss(self, h, pos_t, neg_t, margin=1.0, lambda_reg=0.01):
        # Calculate distances between head and positive tail embeddings for positive pairs
        positive_distances = torch.pairwise_distance(h, pos_t)

        # Calculate distances between head and negative tail embeddings for negative pairs
        negative_distances = torch.pairwise_distance(h, neg_t)

        # Calculate the contrastive loss
        loss_positive = F.relu(positive_distances - margin)  # Loss for positive pairs
        loss_negative = F.relu(margin - negative_distances)  # Loss for negative pairs

        # Calculate L2 regularization term
        l2_regularization = torch.norm(h) + torch.norm(pos_t) + torch.norm(neg_t)

        # Sum up the losses, apply regularization, and take the mean
        loss_contrastive = torch.mean(loss_positive) + torch.mean(loss_negative) + lambda_reg * l2_regularization

        return loss_contrastive

    def calc_kg_relationship_loss(self, h_embed, pos_t_embed, neg_t_embed, r_embed, W_r):
        # TransR


        r_mul_h = torch.bmm(h_embed.unsqueeze(1), W_r).squeeze(1)  # (kg_batch_size, relation_dim)
        r_mul_pos_t = torch.bmm(pos_t_embed.unsqueeze(1), W_r).squeeze(1)  # (kg_batch_size, relation_dim)
        r_mul_neg_t = torch.bmm(neg_t_embed.unsqueeze(1), W_r).squeeze(1)  # (kg_batch_size, relation_dim)

        # Equation (1)
        pos_score = torch.sum(torch.pow(r_mul_h + r_embed - r_mul_pos_t, 2), dim=1)  # g(h, r, t)
        neg_score = torch.sum(torch.pow(r_mul_h + r_embed - r_mul_neg_t, 2), dim=1)  # g'(h, r, t)

        # Equation (2)
        # kg_loss = F.softplus(pos_score - neg_score)
        # Pairwise Ranking Loss
        kg_loss = (-1.0) * F.logsigmoid(neg_score - pos_score)
        kg_loss = torch.mean(kg_loss)

        l2_loss = _L2_loss_mean(r_mul_h) + _L2_loss_mean(r_embed) + _L2_loss_mean(r_mul_pos_t) + _L2_loss_mean(r_mul_neg_t)

        kg_relationship_loss = kg_loss + self.kg_l2loss_lambda * l2_loss

        return kg_relationship_loss

    def calc_graph_triplet_loss(self, h, pos_t, neg_t, margin=0.5):
        positive_distance = F.pairwise_distance(h, pos_t, p=2)
        negative_distance = F.pairwise_distance(h, neg_t, p=2)
        loss = torch.clamp(positive_distance - negative_distance + margin, min=0.0000001).mean()
        return loss

    def calc_angular_triplet_loss(self, h, pos_t, neg_t, margin=0.5):
        # Normalize the embeddings to unit length to compute cosine similarity
        h_normalized = F.normalize(h, dim=-1)
        pos_t_normalized = F.normalize(pos_t, dim=-1)
        neg_t_normalized = F.normalize(neg_t, dim=-1)

        # Compute cosine similarity between the embeddings
        positive_similarity = torch.cosine_similarity(h_normalized, pos_t_normalized, dim=-1)
        negative_similarity = torch.cosine_similarity(h_normalized, neg_t_normalized, dim=-1)

        # Compute the angular triplet loss with margin
        loss = torch.clamp(negative_similarity - positive_similarity + margin, min=0.0000001).mean()

        return loss

    # def calc_kg_loss_new(self, h, r, pos_t, neg_t, kg_mode):
    #     """
    #     h:      (kg_batch_size)
    #     r:      (kg_batch_size)
    #     pos_t:  (kg_batch_size)
    #     neg_t:  (kg_batch_size)
    #     """
    #     all_entity_embed, all_user_embed = self.message_passing()
    #     user_mode = False
    #     if kg_mode == 'E-E':
    #         h_embed = self.entity_embed(h)  # (kg_batch_size, embed_dim)
    #         h_all_embed = all_entity_embed[h]
    #     elif kg_mode == 'U-E':
    #         user_mode = True
    #         h_embed = self.user_embed(h)  # (kg_batch_size, embed_dim)
    #         h_all_embed = all_user_embed[h]
    #     else:
    #         return 0.9999
    #
    #     pos_t_embed = self.entity_embed(pos_t)  # (kg_batch_size, embed_dim)
    #     neg_t_embed = self.entity_embed(neg_t)  # (kg_batch_size, embed_dim)
    #     #
    #     pos_t_all_embed = all_entity_embed[pos_t]
    #     neg_t_all_embed = all_entity_embed[neg_t]
    #
    #     total_loss = 0
    #     for one_r in torch.unique(r):
    #         index_list = torch.where(r == one_r)
    #         r_embed = self.relation_embed(r)  # (kg_batch_size, relation_dim)
    #         W_r = self.trans_M[r]  # (kg_batch_size, embed_dim, relation_dim)
    #
    #         h_embed_f = h_embed[index_list]
    #         pos_t_embed_f = pos_t_embed[index_list]
    #         neg_t_embed_f = neg_t_embed[index_list]
    #         r_embed_f = r_embed[index_list]
    #         W_r_f = W_r[index_list]
    #         kg_relationship_loss = self.calc_kg_relationship_loss(h_embed_f, pos_t_embed_f, neg_t_embed_f, r_embed_f, W_r_f)
    #
    #
    #         total_loss += kg_relationship_loss
    #
    #
    #
    #     if user_mode:
    #         loss = 1000 * total_loss
    #     else:
    #         loss = 1000 * total_loss
    #
    #
    #     return loss

    def __user_node_index_to_remap_user_index(self, node_indices: torch.Tensor):
        return node_indices - self.n_entities

    def calc_kg_loss(self, h, r, pos_t, neg_t, kg_mode, mpass_needed=False):
        """
        h:      (kg_batch_size)
        r:      (kg_batch_size)
        pos_t:  (kg_batch_size)
        neg_t:  (kg_batch_size)
        """
        all_entity_embed, all_user_embed = self.entity_embeds_message_passed, self.user_embeds_message_passed
        if mpass_needed or all_entity_embed is None or all_user_embed is None:
            all_entity_embed, all_user_embed = self.message_passing()

        user_mode = False
        if kg_mode == LABEL.Entity_to_Entity:
            h_embed = self.entity_embed(h)  # (kg_batch_size, embed_dim)
            h_all_embed = all_entity_embed[h]
        elif kg_mode == LABEL.User_to_Entity or kg_mode == LABEL.Preference:
            user_mode = True
            h_embed = self.user_embed(h - self.n_entities)  # (kg_batch_size, embed_dim)
            h_all_embed = all_user_embed[h - self.n_entities]
        else:
            return 0.9999

        pos_t_embed = self.entity_embed(pos_t)  # (kg_batch_size, embed_dim)
        neg_t_embed = self.entity_embed(neg_t)  # (kg_batch_size, embed_dim)
        #
        pos_t_all_embed = all_entity_embed[pos_t]
        neg_t_all_embed = all_entity_embed[neg_t]

        # logging.info(
        #     f"Head max : {max(r.tolist())} Head min : {min(r.tolist())} User count : {self.n_users} User Embeds : {self.user_embed.weight.data.size()}")

        r_embed = self.relation_embed(r)  # (kg_batch_size, relation_dim)
        W_r = self.trans_M[r]  # (kg_batch_size, embed_dim, relation_dim)

        kg_relationship_loss = self.calc_kg_relationship_loss(h_embed, pos_t_embed, neg_t_embed, r_embed, W_r)
        # triplet_loss = nn.TripletMarginLoss(margin=1.0, p=2)
        triplet_loss = self.calc_graph_triplet_loss




        if user_mode:
            # contrastive_loss = self.calc_kg_contrastive_loss(h_embed, pos_t_embed, neg_t_embed)
            # t_loss = triplet_loss(h_all_embed, pos_t_all_embed, neg_t_all_embed)
            angular_triplet_loss = self.calc_angular_triplet_loss
            a_t_loss = angular_triplet_loss(h_all_embed, pos_t_all_embed, neg_t_all_embed)
            loss = 100 * (kg_relationship_loss + a_t_loss)
        else:
            # h_all_embed = all_entity_embed[h]
            # pos_t_all_embed = all_entity_embed[pos_t]
            # neg_t_all_embed = all_entity_embed[neg_t]
            contrastive_loss = self.calc_kg_contrastive_loss(h_embed, pos_t_embed, neg_t_embed)
            t_loss = triplet_loss(h_all_embed, pos_t_all_embed, neg_t_all_embed)
            angular_triplet_loss = self.calc_angular_triplet_loss
            a_t_loss = angular_triplet_loss(h_all_embed, pos_t_all_embed, neg_t_all_embed)
            loss = kg_relationship_loss + 0.5 * a_t_loss + 0.5 * contrastive_loss + 0.5 * t_loss
            # loss = 100 * (kg_relationship_loss + a_t_loss)
            # print(f"kg_relationship_loss : {kg_relationship_loss}\tt_loss : {t_loss}\ta_t_loss : {a_t_loss}")

        # print(f"kg_relationship_loss : {kg_relationship_loss}")
        # print(f"constructive_loss : {constructive_loss}")

        # if user_mode:
        #     loss = kg_relationship_loss
        # else:
        #     loss = kg_relationship_loss + constructive_loss

        # loss = graph_constructive_loss
        # loss = kg_relationship_loss
        # loss = constructive_loss

        # logging.info(f"\n\n\nkg Loss : {loss} training model {kg_mode}")

        return loss

    def update_attention_batch(self, h_list, t_list, r_idx, kg_mode):
        r_embed = self.relation_embed.weight[r_idx]
        W_r = self.trans_M[r_idx]

        if kg_mode == 'E-E':
            h_embed = self.entity_embed.weight[h_list]
            t_embed = self.entity_embed.weight[t_list]
        elif kg_mode == 'U-E':
            h_embed = self.user_embed.weight[h_list]
            t_embed = self.entity_embed.weight[t_list]
        else:
            raise Exception("Wrong KG mode")

        # Equation (4)
        r_mul_h = torch.matmul(h_embed, W_r)
        r_mul_t = torch.matmul(t_embed, W_r)
        v_list = torch.sum(r_mul_t * torch.tanh(r_mul_h + r_embed), dim=1)
        return v_list

    def update_attention(self, h_list, t_list, r_list, relations, kg_mode):
        device = self.A_in.device

        rows = []
        cols = []
        values = []

        for r_idx in relations:
            if r_idx in torch.unique(r_list):
                index_list = torch.where(r_list == r_idx)
                batch_h_list = h_list[index_list]
                batch_t_list = t_list[index_list]

                batch_v_list = self.update_attention_batch(batch_h_list, batch_t_list, r_idx, kg_mode)
                rows.append(batch_h_list)
                cols.append(batch_t_list)
                values.append(batch_v_list)

        rows = torch.cat(rows)
        cols = torch.cat(cols)
        values = torch.cat(values)

        indices = torch.stack([rows, cols])
        shape = self.A_in.shape
        A_in = torch.sparse.FloatTensor(indices, values, torch.Size(shape))

        # Equation (5)
        A_in = torch.sparse.softmax(A_in.cpu(), dim=1)
        self.A_in.data = A_in.to(device)

    def compare(self, id1, r, id2):
        import torch.nn.functional as F

        all_embed = self.entity_user_embed.weight

        h_embed = all_embed[id1]
        t_embed = all_embed[id2]
        r_embed = self.relation_embed.weight[r]
        W_r = self.trans_M[r]

        r_mul_h = torch.matmul(W_r, h_embed.unsqueeze(1)).squeeze(1)
        r_mul_pos_t = torch.matmul(W_r, t_embed.unsqueeze(1)).squeeze(1)

        pos_score = torch.sum(torch.pow(r_mul_h + r_embed - r_mul_pos_t, 2))
        kg_score = (-1.0) * F.logsigmoid(pos_score)

        all_entity_embed, all_user_embed = self.message_passing()  # (n_users + n_entities, concat_dim)
        user_embed = all_user_embed[[id1]]  # (n_users, concat_dim)
        item_embed = all_user_embed[[id2]]
        cf_score = F.cosine_similarity(user_embed, item_embed)

        score = f"KG Score : {kg_score}\nCF Score : {cf_score}"

        return score

        # embedding_1 = all_embed[id1]
        # embedding_2 = all_embed[id2]
        # embedding_1 = embedding_1.reshape(1, -1)
        # embedding_2 = embedding_2.reshape(1, -1)
        #
        # embedding_1 = F.normalize(embedding_1, p=2, dim=1)
        # embedding_2 = F.normalize(embedding_2, p=2, dim=1)
        #
        # similarity = F.cosine_similarity(embedding_1, embedding_2)

        # return similarity.item()


    def calculate_cb_score(self, user_ids, all_user_embed, data_sampler):
        result = torch.zeros(len(all_user_embed))
        matched_ids = data_sampler.get_matched_interactions(user_ids[0])
        for matched_id in matched_ids:
            matched_users_embeddings = all_user_embed[[matched_id]]
            scores = self.UTILS.cosine_similarity(matched_users_embeddings, all_user_embed)
            result += scores[0]
        return result

    def calc_score(self, user_ids, item_ids, new_users=False, new_items=False):

        all_entity_embed, all_user_embed = self.entity_embeds_message_passed, self.user_embeds_message_passed
        if (new_users or new_items) or (all_entity_embed is None or all_user_embed is None):
            all_entity_embed, all_user_embed = self.message_passing()

        cf_scores = self.calc_reciprocal_score(user_ids[0], user_ids[1], item_ids[0], item_ids[1], all_user_embed)

        # cf_scores = self.calc_reciprocal_score(user_active_remap_ids, user_passive_remap_ids, item_active_remap_ids, item_passive_remap_ids, all_user_embed, data_sampler)
        # kg_scores = self.calc_kg_relevance_score(user_ids, item_ids, all_user_embed, all_entity_embed)
        # cb_scores = self.calculate_cb_score(user_ids, all_user_embed, data_sampler)

        scores = cf_scores
        # scores = kg_scores + cf_scores

        # scores = torch.sigmoid(scores)

        # sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        #
        # print("Scores : ", sorted_scores[:20])
        # print('cb_scores:', cb_scores)
        return scores

    def calc_reciprocal_score(self, user_active_remap_ids, user_passive_remap_ids, item_active_remap_ids, item_passive_remap_ids, all_user_embed):
        # users_active_ids = data_sampler.get_active(all_users_ids.tolist())
        # users_passive_ids = data_sampler.get_passive(all_users_ids.tolist())
        # items_active_ids = data_sampler.get_active(all_items_ids.tolist())
        # items_passive_ids = data_sampler.get_passive(all_items_ids.tolist())

        # IDs
        user_active_remap_ids = torch.tensor(user_active_remap_ids, dtype=torch.int64)
        user_passive_remap_ids = torch.tensor(user_passive_remap_ids, dtype=torch.int64)
        item_active_remap_ids = torch.tensor(item_active_remap_ids, dtype=torch.int64)
        item_passive_remap_ids = torch.tensor(item_passive_remap_ids, dtype=torch.int64)

        # Index_Correction - Entity_User_embed scale to User_embed scale
        user_active_remap_ids = user_active_remap_ids - self.n_entities
        user_passive_remap_ids = user_passive_remap_ids - self.n_entities
        item_active_remap_ids = item_active_remap_ids - self.n_entities
        item_passive_remap_ids = item_passive_remap_ids - self.n_entities

        logging.info(f'\n\n\n\n\nuser active remap ids: {user_active_remap_ids}')
        logging.info(f'\n\n\n\n\nitem_active_remap_ids: {item_active_remap_ids}')
        logging.info(f'\n\n\n\n\nitem_passive_remap_ids: {item_passive_remap_ids}\n\n')

        # logging.info(f'\n\n\n\n\nuser active remap ids: {user_active_remap_ids}')
        users_active_embeddings = all_user_embed[user_active_remap_ids]
        users_passive_embeddings = all_user_embed[user_passive_remap_ids]
        items_active_embeddings = all_user_embed[item_active_remap_ids]
        items_passive_embeddings = all_user_embed[item_passive_remap_ids]

        U_I_Score = torch.mm(users_active_embeddings, items_passive_embeddings.transpose(0, 1))
        I_U_Score = torch.mm(users_passive_embeddings, items_active_embeddings.transpose(0, 1))

        U_I_Score = torch.sigmoid(U_I_Score)
        I_U_Score = torch.sigmoid(I_U_Score)

        # if is_prediction:
        #     Score = self.UTILS.Harmonic_Mean(U_I_Score, I_U_Score)
        #     # Score = 2 / (1 / U_I_Score + 1 / I_U_Score)  # Harmonic mean
        # else:
        #     Score = U_I_Score + I_U_Score

        Score = U_I_Score / 2 + I_U_Score / 2


        # print(f"Reciprocal Scores : {list(Score[0])}")

        # Score_hm = torch.sigmoid(Score)

        return Score

    def calc_kg_relevance_score(self, user_ids, item_ids, all_user_embed, all_entity_embed):
        """
        Generate scores for all users for each target user based on their similarity with entities.
        """

        user_embeds = all_user_embed[user_ids]
        item_embeds = all_user_embed[item_ids]

        # Calculate similarity scores between target users and entities
        users_entity_scores = torch.matmul(user_embeds, all_entity_embed.t())
        # Calculate similarity scores between all users and entities
        items_entity_scores = torch.matmul(item_embeds, all_entity_embed.t())
        # Generate scores for all users for each target user by comparing the similarity scores
        scores = torch.matmul(users_entity_scores, items_entity_scores.t())

        # Normalize the scores using softmax along the dimension of all users
        normalized_scores = F.softmax(scores, dim=1)

        return normalized_scores

    def get_embeddings(self):
        all_entity_embed, all_user_embed = self.entity_embeds_message_passed, self.user_embeds_message_passed
        if all_entity_embed is None or all_user_embed is None: all_entity_embed, all_user_embed = self.message_passing()
        return all_entity_embed, all_user_embed




    def forward(self, *input, mode):
        if mode == Training_Mode.CF:
            return self.calc_total_cf_loss(*input)
        if mode in [Training_Mode.KG, Training_Mode.PREF]:
            return self.calc_kg_loss(*input)
        if mode == Training_Mode.ATTN:
            return self.update_attention(*input)
        if mode == Training_Mode.PRED:
            return self.calc_score(*input)



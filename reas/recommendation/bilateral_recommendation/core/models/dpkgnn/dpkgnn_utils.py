import torch


class DPKGNN_Utils:

    @staticmethod
    def cosine_similarity(embeddings1, embeddings2):
        # Compute cosine similarity between two sets of embeddings
        dot_product = torch.matmul(embeddings1, embeddings2.t())
        norm1 = torch.norm(embeddings1, dim=1, keepdim=True)
        norm2 = torch.norm(embeddings2, dim=1, keepdim=True)
        similarity = dot_product / (norm1 * norm2.t())
        return similarity

    @staticmethod
    def find_lookalike_users(target_user_id, from_users_lookup_ids: list, model):
        # target_users_remap_ids = [self.data.remap_id(target_user_id)]
        # from_users_remap_ids = [self.data.remap_id(id_) for id_ in from_users_lookup_ids]

        if model.entity_embeds_message_passed is None: model.message_passing()

        target_users_embeddings = model.user_embeds_message_passed[target_user_id]
        from_users_embeddings = model.user_embeds_message_passed[from_users_lookup_ids]

        scores = DPKGNN_Utils.cosine_similarity(target_users_embeddings, from_users_embeddings)

        return scores

    @staticmethod
    def compare_user_entities(self, entity_lookup_ids: list, users_lookup_ids: list, model_path):
        from .dpkgnn_model import DPKGNN
        entity_remap_ids = [self.data.remap_id(id_) for id_ in entity_lookup_ids]
        users_remap_ids = [self.data.remap_id(id_) for id_ in users_lookup_ids]

        # load model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args = self.feature_config
        data = self.data
        model: DPKGNN = DPKGNN(args, data.n_users, data.n_entities, data.n_relations, data.lookup_id_node_index_mappings,
                               data.A_in)
        model_path = model_path if model_path else args.pretrain_model_path.format("")
        # model = load_model(model, model_path)
        model.to(device)

        entity_embeddings = model.get_entity_embeddings(entity_remap_ids)
        user_embeddings = model.get_user_embeddings(users_remap_ids)

        scores = DPKGNN_Utils.cosine_similarity(entity_embeddings, user_embeddings)

        return scores

    @staticmethod
    def compare(id1, r, id2, config=None, data=None):
        from .dpkgnn_model import DPKGNN
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args = config
        data = data

        # load model
        model = DPKGNN(args, data.n_users, data.n_entities, data.n_relations, data.lookup_id_node_index_mappings, data.A_in)
        # model = load_model(model, args.pretrain_model_path)
        model.to(device)

        similarity = model(id1, r, id2, mode="compare")
        return similarity

    @staticmethod
    def compare_entities(self, entity_id, other_entities, model):
        entity_remap_ids = [self.data.remap_id(entity_id)]
        other_entities_remap_ids = [self.data.remap_id(id_) for id_ in other_entities]

        if model.entity_embeds_message_passed is None: model.message_passing()
        entity_embeddings = model.entity_embeds_message_passed[entity_remap_ids]
        other_entities_embeddings = model.entity_embeds_message_passed[other_entities_remap_ids]

        scores = DPKGNN_Utils.cosine_similarity(entity_embeddings, other_entities_embeddings)

        return scores

    @staticmethod
    def Mean(a: torch.Tensor, b: torch.Tensor):
        mean_ab = (a + b) / 2
        return mean_ab

    @staticmethod
    def Harmonic_Mean(a:torch.Tensor, b:torch.Tensor, epsilon=1e-6):
        reciprocal_a = torch.reciprocal(a.clone())
        reciprocal_b = torch.reciprocal(b.clone())

        # Handle zero elements by replacing them with epsilon
        reciprocal_a[a == 0] = epsilon
        reciprocal_b[b == 0] = epsilon

        # Compute harmonic mean element-wise
        harmonic_mean_ab = 2 / (reciprocal_a + reciprocal_b)

        return harmonic_mean_ab

    @staticmethod
    def sort_ids_by_scores(ids, scores):
        zipped_ = zip(ids, scores)
        sorted_ = sorted(zipped_, key=lambda x: x[1], reverse=True)
        return dict(sorted_)

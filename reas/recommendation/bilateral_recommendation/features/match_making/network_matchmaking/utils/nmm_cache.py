


class Feature_Cache:

    def __init__(self):
        self.__cache = collections.defaultdict(tuple)

    def __cached_wrapper(self):
        wrapper = self.__cache["dpkgnn_wrapper"]
        if wrapper:
            return wrapper
        else:
            return DPKGNN_wrapper(self.config)

    def __cached_loader(self, data_dir):
        loader = self.__cached[data_dir]
        if loader:
            return loader
        else:
            users, entities, relations = get_entities(data_dir)
            return DataLoaderDPKGNN(config, users, entities, relations, data_dir)

    def __cached_model(self, org_id, event_id):
        cache_id = f"MODEL_{org_id}_{event_id}"
        model_kg, model_user_kg, model_cf = self.__cached[cache_id]

        if model_kg is None: model_kg = self.__read_model(org_id, event_id, "KG")
        if model_user_kg is None: model_user_kg = self.__read_model(org_id, event_id, "User_KG")
        if model_cf is None: model_cf = self.__read_model(org_id, event_id, "User_CF")

        self.__cached[cache_id] = model_kg, model_user_kg, model_cf
        return model_kg, model_user_kg, model_cf

        # if model_type == 'KG':
        #     return model_kg
        # elif model_type == 'U_KG':
        #     return model_user_kg
        # elif model_type == 'CF':
        #     return model_cf
        # else:
        #     raise Exception(f"Unknown Model Type to get from cache : {model_type}")

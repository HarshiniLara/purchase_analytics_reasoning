class PredictionInput:
    def __init__(self):
        self.user_ids = None
        self.last_buy_ids = None
        self.purchase_sequence = None
        self.user_features = None
        self.recommended_products = []
        self.last_bought_product_id_with_weights = None
        self.purchase_probabilities: list[list[int]] = [[]]
        self.summary_category: str = ''
        self.next_buy_time = []
        self.static_key = []
        self.dynamic_key = []
        self.count = []
        self.modules: dict[str, str] = {}
        self.col_mapping: dict[str, str] = {}

    def set_user_id(self, user_id):
        self.user_ids = user_id

    def set_recommended_products(self, recommended_products):
        self.recommended_products = recommended_products

    def set_last_buy_id(self, last_buy_id):
        self.last_buy_ids = last_buy_id

    def set_purchase_sequence(self, purchase_sequence):
        self.purchase_sequence = purchase_sequence

    def set_user_features(self, user_features):
        self.user_features = user_features

    def set_last_bought_product_id_with_weights(self, last_bought_product_id_with_weight):
        self.last_bought_product_id_with_weights = last_bought_product_id_with_weight

    def set_modules(self, modules):
        self.modules = modules

    def set_col_mapping(self, col_mapping):
        self.col_mapping = col_mapping
    
    def get_modules(self):
        return self.modules
    
    def get_col_mapping(self):
        return self.col_mapping

    def get_user_id(self):
        return self.user_ids

    def get_last_buy_id(self):
        return self.last_buy_ids

    def get_purchase_sequence(self):
        return self.purchase_sequence

    def get_user_features(self):
        return self.user_features

    def get_recommended_products(self):
        return self.recommended_products

    def get_last_bought_products_with_weights(self):
        return self.last_bought_product_id_with_weights

    def set_purchase_probabilities(self, purchase_probabilities):
        for prob_list in purchase_probabilities:
            for i in range(len(prob_list)):
                if prob_list[i]<10:
                    prob_list[i] = 10
        self.purchase_probabilities = purchase_probabilities

    def get_purchase_probabilities(self):
        return self.purchase_probabilities

    def set_summary_category(self, summary_category):
        self.summary_category = summary_category

    def get_summary_category(self):
        return self.summary_category

    def set_next_buy_time(self, next_buy_time):
        self.next_buy_time = next_buy_time

    def get_next_buy_time(self):
        return self.next_buy_time

    def set_static_key(self, static_key):
        self.static_key = static_key

    def get_static_key(self):
        return self.static_key

    def set_dynamic_key(self, dynamic_key):
        self.dynamic_key = dynamic_key

    def get_dynamic_key(self):
        return self.dynamic_key

    def get_count(self):
        return self.count

    # Setter method for count
    def set_count(self, count):
        self.count = count


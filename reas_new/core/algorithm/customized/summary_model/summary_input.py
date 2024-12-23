class SummaryInput:
    def __init__(self):
        self.user_ids: list[str] = []
        self.recommended_products: list[list[str]] = [[]]
        self.last_purchased_product: list[str] = []
        self.recommended_products_with_count: list[dict] = [dict()]  # c w b a b & fbt
        self.model_name: str = ''
        self.purchase_probability: list[list[float]] = [[]]
        self.category_type: str = ''
        self.top_recommended_product_count: list[list[int]] = [[]]  # c w b a b  & fbt
        self.recommended_product_with_score: list[dict] = []  # next buy
        self.modules: dict[str, str] = {}

    def set_user_ids(self, user_ids: list[str]):
        self.user_ids = user_ids

    def set_recommended_products(self, recommended_products: list[list[str]]):
        self.recommended_products = recommended_products

    def set_recommended_products_with_count(self, recommended_products_with_count: list[dict]):
        self.recommended_products_with_count = recommended_products_with_count

    def set_purchase_probability(self, purchase_probability: list[list[float]]):
        self.purchase_probability = purchase_probability

    def set_category_type(self, category_type: str):
        self.category_type = category_type

    def set_model_name(self, model_name: str):
        self.model_name = model_name

    def set_top_recommended_product_count(self, top_recommended_product_count: list[list[int]]):
        self.top_recommended_product_count = top_recommended_product_count

    def set_last_purchased_product(self, last_purchased_product: list[str]):
        self.last_purchased_product = last_purchased_product

    def set_recommended_product_with_score(self, recommended_product_with_score: list[dict]):
        self.recommended_product_with_score = recommended_product_with_score

    def set_modules(self, modules: list[dict[str, str]]):
        self.modules = modules

    def get_user_ids(self):
        return self.user_ids

    def get_recommended_products(self):
        return self.recommended_products

    def get_last_purchased_products(self):
        return self.last_purchased_product

    def get_recommended_products_with_count(self):
        return self.recommended_products_with_count

    def get_purchase_probability(self):
        return self.purchase_probability

    def get_category_type(self):
        return self.category_type

    def get_model_name(self):
        return self.model_name

    def get_top_recommended_product_count(self):
        return self.top_recommended_product_count

    def get_recommended_product_with_score(self):
        return self.recommended_product_with_score
    
    def get_modules(self):
        return self.modules

    

    
    


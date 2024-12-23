from abc import ABC, abstractmethod
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.loaders.loader_dpkgnn import DataLoaderDPKGNN


class DataSamplerDPKGNN(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def get_kg_batch_data(self, *args):
        pass

    @abstractmethod
    def get_explicit_pref_batch_data(self, *args):
        pass

    @abstractmethod
    def get_cf_batch_data(self, *args):
        pass

    @abstractmethod
    def get_triplets_count(self, *args):
        pass
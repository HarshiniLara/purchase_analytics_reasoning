from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.core.loaders.loader_dpkgnn import DataLoaderDPKGNN
from .nmm_zos_object import ZOS_Object
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST

class Data_Loader(ZOS_Object):
    key_idfr = CONST.ZOS_DATA_LOADER
    def __init__(self, zgid):
        super().__init__(zgid)

        self.object : DataLoaderDPKGNN = None
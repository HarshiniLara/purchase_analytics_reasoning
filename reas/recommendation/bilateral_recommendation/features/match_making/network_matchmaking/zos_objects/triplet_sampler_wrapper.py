from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.core.triplets_sampler import Triplet_Sampler
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from .nmm_zos_object import ZOS_Object

class Triplet_Sampler_Wrapper(ZOS_Object):
    key_idfr = CONST.ZOS_DATA_SAMPLER
    def __init__(self, zgid, triplet_sampler:Triplet_Sampler=None):
        super().__init__(zgid)
        self.object : Triplet_Sampler = triplet_sampler
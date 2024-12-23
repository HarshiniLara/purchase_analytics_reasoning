from .nmm_zos_object import ZOS_Object
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST


class Models(ZOS_Object):
    key_idfr = CONST.ZOS_MODELS
    def __init__(self, zgid):
        super().__init__(zgid)

        self.model_kg = None
        self.model_user_kg = None
        self.model_cf = None

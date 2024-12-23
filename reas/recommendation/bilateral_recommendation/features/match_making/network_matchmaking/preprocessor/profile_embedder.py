from sentence_transformers import SentenceTransformer
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST
from ..utils.nmm_utils import NMM_Utils
import logging


class Profile_Embedder:
    def embed(self, profile):
        model = NMM_Utils.get_sentence_transformer_model(CONST.Text_Models.PARAPHRASE_MODEL)
        if model:
            profile_dict = profile.to_dict()
            profile_info = []
            for one in list(profile_dict.values()):
                if isinstance(one, str):
                    profile_info.append(one)
                elif isinstance(one, list):
                    for i in one:
                        profile_info.append(i)

            return model.encode(" :: ".join(profile_info))
        else:
            logging.info("NMM ::::::: Profile Embedder :::: Model not found...")
            return None

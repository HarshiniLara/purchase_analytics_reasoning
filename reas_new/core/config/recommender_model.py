"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   15/01/24

"""
from enum import Enum

from src.PurchaseAnalytics.reas_new.core.algorithm.attention.din import DeepInterestNetwork
from src.PurchaseAnalytics.reas_new.core.algorithm.co_occurrence.co_occurrence_matrix import CoOccurrenceMatrix
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.next_purchase_date import NextPurchaseDateModel
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.reasoning_finder import ReasoningFinder
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.recurrence_finder import RecurrenceFinder
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.reference_customer import ReferenceCustomer
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.summary_model.summary_model import SummaryGenerator
from src.PurchaseAnalytics.reas_new.core.algorithm.deeplearning.deep_fm import DeepFMModel
from src.PurchaseAnalytics.reas_new.core.algorithm.deeplearning.wide_and_deep import WideAndDeepModel
from src.PurchaseAnalytics.reas_new.core.algorithm.factorisation_machine.cold_start_light_fm import ColdStartLightFM
from src.PurchaseAnalytics.reas_new.core.algorithm.graph.pixie import Pixie
from src.PurchaseAnalytics.reas_new.core.algorithm.pattern_mining.swt import SWT


class _FIRST_BUY_MODELS(Enum):
    LIGHT_FM = ColdStartLightFM
    DEEP_FM = DeepFMModel
    WIDE_AND_DEEP = WideAndDeepModel


class _FREQUENTLY_BOUGHT_TOGETHER_MODELS(Enum):
    TRANSACTION_CO_MATRIX = CoOccurrenceMatrix
    PIXIE_FB = Pixie


class _NEXT_BUY_MODELS(Enum):
    DIN = DeepInterestNetwork
    SUBSEQ = SWT


class _NEXT_PURCHASE_DATE_MODELS(Enum):
    NEXT_PURCHASE_DATE = NextPurchaseDateModel


class _CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT_MODELS(Enum):
    USER_CO_MATRIX = CoOccurrenceMatrix
    PIXIE_CWBAB = Pixie


class _SUMMARY_MODELS(Enum):
    SUMMARY_MODEL = SummaryGenerator

class _RE_BUY_MODELS(Enum):
    RECURRENCE_FINDER = RecurrenceFinder


class _REFERENCE_CUSTOMER_MODELS(Enum):
    REFERENCE_CUSTOMER = ReferenceCustomer


class _REASONING_MODEL(Enum):
    REASONING_MODEL = ReasoningFinder


class RecommenderModel(Enum):
    FIRST_BUY = _FIRST_BUY_MODELS
    FREQUENT_BUY = _FREQUENTLY_BOUGHT_TOGETHER_MODELS
    CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT = _CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT_MODELS
    NEXT_BUY = _NEXT_BUY_MODELS
    RE_BUY = _RE_BUY_MODELS
    REFERENCE_CUSTOMER = _REFERENCE_CUSTOMER_MODELS
    REASONING_MODEL = _REASONING_MODEL
    NEXT_PURCHASE_DATE = _NEXT_PURCHASE_DATE_MODELS
    SUMMARY = _SUMMARY_MODELS


class AllRecommender:
    TO_BE_TRAINED_LIST = [member.name for member in RecommenderModel]
    TO_BE_PREDICTED_LIST = [member.name for member in RecommenderModel]



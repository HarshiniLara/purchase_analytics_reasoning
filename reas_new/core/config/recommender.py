from enum import Enum

from src.PurchaseAnalytics.reas_new.core.recommender.cwbab import Cwbab
from src.PurchaseAnalytics.reas_new.core.recommender.first_buy import FirstBuy
from src.PurchaseAnalytics.reas_new.core.recommender.frequent_buy import FrequentBuy
from src.PurchaseAnalytics.reas_new.core.recommender.insights import Insights
from src.PurchaseAnalytics.reas_new.core.recommender.next_buy import NextBuy
from src.PurchaseAnalytics.reas_new.core.recommender.npd import NextPurchaseDate
from src.PurchaseAnalytics.reas_new.core.recommender.re_buy import RecurrenceFinder
from src.PurchaseAnalytics.reas_new.core.recommender.reference_customer import ReferenceCustomer
from src.PurchaseAnalytics.reas_new.core.recommender.summary import Summary


class Recommender(Enum):
    FIRST_BUY = FirstBuy
    FREQUENT_BUY = FrequentBuy
    CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT = Cwbab
    NEXT_BUY = NextBuy
    RE_BUY = RecurrenceFinder
    REFERENCE_CUSTOMER = ReferenceCustomer
    NEXT_PURCHASE_DATE = NextPurchaseDate
    REASONING_MODEL = Insights
    SUMMARY = Summary




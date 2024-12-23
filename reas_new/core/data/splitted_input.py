"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   17/01/24

"""
from reas_new.core.utils import constants


class DataStore:
    def __init__(self, transaction_data=None, user_data=None, product_data=None):
        self.transaction_data = transaction_data
        self.user_data = user_data
        self.product_data = product_data


class TrainTestSplit:
    def __init__(
            self,
            train_split: DataStore = None,
            test_split: DataStore = None,
            status: str = constants.Status.FAILURE.name,
            category: str = None
    ) -> None:
        self.train_split = train_split
        self.test_split = test_split
        self.category = category
        self.status = status


class SplittedInput:
    def __init__(self):
        self.status: str = constants.Status.FAILURE.name
        self.first_buy = None
        self.frequently_bought_together = None
        self.customer_who_bought_also_bought = None
        self.next_buy = None
        self.rebuy = None

    def get_status(self):
        return self.status

    def set_status(self, value):
        self.status = value

    def set_first_buy_split(self, first_buy: TrainTestSplit=None):
        self.first_buy = first_buy

    def set_frequent_buy_split(self, frequently_bought_together: TrainTestSplit=None):
        self.frequently_bought_together = frequently_bought_together

    def set_customer_who_bought_also_bought_split(self,
                                                  customer_who_bought_also_bought: TrainTestSplit=None):
        self.customer_who_bought_also_bought = customer_who_bought_also_bought

    def set_next_buy_split(self, next_buy: TrainTestSplit=None):
        self.next_buy = next_buy

    def set_rebuy_split(self, rebuy: TrainTestSplit=None):
        self.rebuy = rebuy

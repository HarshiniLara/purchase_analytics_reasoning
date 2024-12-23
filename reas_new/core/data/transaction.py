"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   15/01/24

"""
from reas_new.core.data.dataset import Dataset


class Transaction:
    def __init__(self):
        self._transaction_data = Dataset()
        self._user_column = None
        self._product_column = None
        self._time_stamp_column = None

    def get_transaction_data(self):
        return self._transaction_data

    def set_transaction_data(self, value):
        self._transaction_data = value

    def get_user_column(self):
        return self._user_column

    def set_user_column(self, value):
        self._user_column = value

    def get_product_column(self):
        return self._product_column

    def set_product_column(self, value):
        self._product_column = value

    def get_time_stamp_column(self):
        return self._time_stamp_column

    def set_time_stamp_column(self, value):
        self._time_stamp_column = value

"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   15/01/24

"""


class Dataset:
    def __init__(self, dataset=None, unique_column=None):
        self._dataset = dataset
        self._unique_column = unique_column

    def get_dataset(self):
        return self._dataset

    def set_dataset(self, value):
        self._dataset = value

    def get_unique_column(self):
        return self._unique_column

    def set_unique_column(self, value):
        self._unique_column = value


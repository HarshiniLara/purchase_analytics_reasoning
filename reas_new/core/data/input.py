"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   15/01/24

"""
from reas_new.core.data.dataset import Dataset
from reas_new.core.data.transaction import Transaction


class Input:
    def __init__(self):

        self._user: Dataset = Dataset()
        self._product: Dataset = Dataset()
        self._transaction: Transaction = Transaction()
        self._holidays = None

    def get_user(self):
        return self._user

    def set_user(self, value):
        self._user = value

    def get_product(self):
        return self._product

    def set_product(self, value):
        self._product = value

    def get_transaction(self):
        return self._transaction

    def set_transaction(self, value):
        self._transaction = value

    def get_holidays(self):
        return self._holidays

    def set_holidays(self, value):
        self._holidays = value






################################################################################################################################
# Create an instance of ReasInput
# reas_input_instance = ReasInput()
#
# # Set Reas ID
# reas_input_instance.set_reas_id("R987654")
#
# # Set user data
# user_data = ReasDataset(dataset={"user1": 25, "user2": 30}, unique_column="user_id")
# reas_input_instance.set_user(user_data)
#
# # Set product data
# product_data = ReasDataset(dataset={"product1": "Category A", "product2": "Category B"}, unique_column="product_id")
# reas_input_instance.set_product(product_data)
#
# # Set transaction data
# transaction_data = ReasTransactionDataset()
# transaction_data.set_unique_id("T123")
# transaction_data.set_user_column("user_id")
# transaction_data.set_product_column("product_id")
# transaction_data.set_time_stamp_column("timestamp")
#
# # Sample transaction dataset
# transaction_dataset = {
#     "user_id": ["user1", "user2", "user1"],
#     "product_id": ["product1", "product2", "product1"],
#     "timestamp": ["2024-01-01 10:00:00", "2024-01-01 12:30:00", "2024-01-02 09:45:00"]
# }
#
# transaction_data.get_transaction_data().set_dataset(transaction_dataset)
#
# # Set transaction dataset for ReasInput
# reas_input_instance.set_transaction(transaction_data)
#
# # Set holidays
# reas_input_instance.set_holidays(["2024-01-01", "2024-12-25"])
#
# # Retrieve values
# reas_id = reas_input_instance.get_reas_id()
# user_data = reas_input_instance.get_user().get_dataset()
# product_data = reas_input_instance.get_product().get_dataset()
# transaction_data = reas_input_instance.get_transaction().get_transaction_data().get_dataset()
# holidays = reas_input_instance.get_holidays()
#
# # Print values
# print("Reas ID:", reas_id)
# print("User Data:", user_data)
# print("Product Data:", product_data)
# print("Transaction Data:", transaction_data)
# print("Holidays:", holidays)


################################################################################################################################


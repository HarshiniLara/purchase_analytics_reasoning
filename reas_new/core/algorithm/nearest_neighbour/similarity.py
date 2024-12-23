import pandas as pd

from src.PurchaseAnalytics.reas_new.core.data.input import Input
from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.config import AbstractRecommender
from src.PurchaseAnalytics.reas_new.feature.crm.data_model.ReasPredictionInput import ReasPredictionInput
from src.PurchaseAnalytics.similarity.v1_1.core.similarityEngine import SimilarityEngine
from src.PurchaseAnalytics.similarity.v1_1.dataUtils.similarityInput import SimilarityInput


class similarity(AbstractRecommender):
    """
    A recommender based on user similarity.

    Attributes:
    - engine: SimilarityEngine object for similarity calculations.
    - extracted_user_dict: Dictionary to store user-product mappings.
    - model: Model object for similarity calculations.
    - dataInfo: Information about the data.
    """
    def __init__(self):
        super().__init__()
        self.engine = SimilarityEngine()
        self.extracted_user_dict = {}
        self.model = None
        self.dataInfo = None

    def train(self, reas_input: Input()):
        """
        Train the similarity model.

        Parameters:
        - reas_input (Input): Input data for training.

        Returns:
        - self: Instance of the similarity class.
        """
        training_df = reas_input.get_user().get_dataset()
        transaction_df = reas_input.get_transaction().get_transaction_data().get_dataset()
        similarity_train_input = SimilarityInput()
        similarity_train_input.setConfigId(reas_input.get_reas_id())
        similarity_train_input.setDataset(
            dataFrame=training_df,
            uniqueColumn=constants.REAS_USER_ID_COLUMN,
        )
        self.model, self.dataInfo = self.engine.trainSimilarity(
            similarityInput=similarity_train_input, enableInstantServing=True,
        )
        transaction_df[constants.REAS_TRANSACTION_DATE_COLUMN] = pd.to_datetime(
            transaction_df[constants.REAS_TRANSACTION_DATE_COLUMN])
        self.extracted_user_dict = transaction_df.loc[
            transaction_df.groupby(constants.REAS_USER_ID_COLUMN)[
                constants.REAS_TRANSACTION_DATE_COLUMN].idxmin(),
            [constants.REAS_USER_ID_COLUMN, constants.REAS_PRODUCT_ID_COLUMN]].set_index(
            constants.REAS_USER_ID_COLUMN)[
            constants.REAS_PRODUCT_ID_COLUMN].to_dict()
        return self

    def retrain(self):
        pass

    def predict(self, prediction_input: ReasPredictionInput, bulk_prediction=False):
        """
        Make predictions using the similarity model.

        Parameters:
        - prediction_input (ReasPredictionInput): Input data for prediction.
        - bulk_prediction (bool): True if bulk prediction is enabled, False otherwise.

        Returns:
        - List of dictionaries: Predicted recommendations.
        """
        users = prediction_input.user_ids
        features = prediction_input.user_features
        prediction_df = pd.DataFrame(features)
        prediction_df[constants.REAS_USER_ID_COLUMN] = users

        similarityPredictionInput = SimilarityInput()
        similarityPredictionInput.setDataset(
            dataFrame=prediction_df,
            uniqueColumn=constants.REAS_USER_ID_COLUMN,
        )
        if bulk_prediction:
            similarity_result = self.engine.predictSimilarityBulk(
                similarityTestInput=similarityPredictionInput,
                model=self.model,
                dataInfo=self.dataInfo,
                kNearestNeighbors=10,
            )
        else:
            similarity_result = self.engine.predictSimilarityInstant(
                similarityTestInput=similarityPredictionInput,
                model=self.model,
                dataInfo=self.dataInfo,
                kNearestNeighbors=10,
            )
        return self.get_first_purchase_product(similarity_result)

    def get_products(self, similarities):
        """
        Get products based on user similarities.

        Parameters:
        - similarities: List of user similarities.

        Returns:
        - List: List of recommended products.
        """
        similar_users = [int(similarity["ID"]) for similarity in similarities]
        products = []
        for similar_user in similar_users:
            product = self.extracted_user_dict.get(similar_user)
            if product is not None:
                products.append(product)
            if len(products) == 3:
                return products
        return products

    def get_first_purchase_product(self, similarity_result):
        """
        Get first purchase products based on similarity results.

        Parameters:
        - similarity_result: Similarity results.

        Returns:
        - List of dictionaries: Predicted recommendations.
        """
        return [{constants.REAS_USER_ID_COLUMN: result['ID'],
                 constants.REAS_RECOMMENDED_PRODUCT_LIST:
                     self.get_products(result["similarities"])} for result in similarity_result]


###################################### TESTING ##################################

# Create an instance of ReasInput
# reas_input_instance = ReasInput()
#
# # Set Reas ID
# reas_input_instance.set_reas_id("surya007")
#
# # Set user data
# user_data = ReasDataset(dataset=pd.DataFrame({"reas_user_id": [1001, 1002, 1003, 1004, 1005],
#                                               "city": ["chennai", "madurai", "trichy", "coimbatore", "chennai"],
#                                               "color": [1, 2, 3, 2, 1]}), unique_column="reas_user_id")
# reas_input_instance.set_user(user_data)
#
# # Set transaction data
# transaction_data = ReasTransactionDataset()
# transaction_data.set_unique_id("T123")
# transaction_data.set_user_column(constants.REAS_USER_ID_COLUMN)
# transaction_data.set_product_column(constants.REAS_PRODUCT_ID_COLUMN)
#
# # Sample transaction dataset
# transaction_dataset = pd.read_csv("/Users/pravin-20530/Documents/GitRepositories/CrmIntelligencePy/NumericAnalytics/src/PurchaseAnalytics/reas_new/core/algorithm/reference_customer/transaction.csv")
#
# transaction_data.get_transaction_data().set_dataset(pd.DataFrame(transaction_dataset))
#
# # Set transaction dataset for ReasInput
# reas_input_instance.set_transaction(transaction_data)
#
# # Retrieve values
# reas_id = reas_input_instance.get_reas_id()
# user_data = reas_input_instance.get_user().get_dataset()
# transaction_data = reas_input_instance.get_transaction().get_transaction_data().get_dataset()
#
# # Print values
# print("Reas ID:\n", reas_id)
# print("User Data:\n", user_data)
# print("Transaction Data:\n", transaction_data)
#
# single_prediction_inp = pd.DataFrame({
#     "reas_user_id": [100],
#     "city": ["chennai"],
#     "color": [1]})
#
# bulk_prediction_inp = pd.DataFrame({
#     "reas_user_id": [100, 1002],
#     "city": ["chennai", "coimbatore"],
#     "color": [1, 2]
# })
#
# ############################## first buy configuration ####################
#
# FBM = FirstBuyModel()
# model_class = FBM.train(reas_input_instance)
# reas_prediction_input = ReasPredictionInput()
# reas_prediction_input.set_user_id(["user_1", "user_2"])
# reas_prediction_input.set_user_features([{"city": "chennai", "color": 2}, {"city": "chennai", "color": 2}])
# single_Prediction_res = FBM.predict(reas_prediction_input, bulk_prediction=True)
# print(single_Prediction_res)

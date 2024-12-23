"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   19/10/23

"""

import pandas as pd
from libreco.data import random_split, DatasetFeat

from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.operations.transform import Transform


class Builder:
    """
    A class for building datasets for recommendation models.

    Attributes:
    - user_data: DataFrame containing user data.
    - product_data: DataFrame containing product data.
    - transaction_data: DataFrame containing transaction data.
    - preprocessed_data: Preprocessed DataFrame.
    - train_data: DataFrame for training.
    - test_data: DataFrame for testing.
    - eval_data: DataFrame for evaluation.
    - fitted_train_data: Fitted training data for LibRecommender.
    - fitted_test_data: Fitted testing data for LibRecommender.
    - fitted_eval_data: Fitted evaluation data for LibRecommender.
    - fitted_data_info: Data info model for LibRecommender.

    Methods:
    """
    def __init__(self, transaction_data, user_data, product_data):
        self.user_data = user_data
        self.product_data = product_data
        self.transaction_data = transaction_data
        self.preprocessed_data = None
        self.train_data = None
        self.test_data = None
        self.eval_data = None
        self.fitted_train_data = None
        self.fitted_test_data = None
        self.fitted_eval_data = None
        self.fitted_data_info = None

    def fit(self) -> 'Builder':
        """
        Fit the dataset for training, testing, and evaluation.

        Returns:
        - Builder: Instance of the Builder class.
        """
        self.__remap_input()
        self.transaction_data[constants.LABEL_COLUMN] = 1
        self.preprocessed_data = self.transaction_data.merge(self.user_data, on=constants.USER_COLUM).merge(self.product_data, on=constants.PRODUCT_COLUMN)
        print("Done 1", self.preprocessed_data.columns)
        self.preprocessed_data = self.preprocessed_data[['user', 'item','label','time'] + [col for col in self.preprocessed_data.columns if col not in ['user', 'item','label','time']]]
        print("Done 2", self.preprocessed_data.columns)

        print("\n\n Came \n\n")
        self.preprocessed_data = self.preprocessed_data.sample(frac=1, random_state=42).reset_index(drop=True)
        self.train_data, self.eval_data, self.test_data = random_split(self.preprocessed_data, multi_ratios=[0.8, 0.1, 0.1], seed=42)

        columns_not_to_consider_in_feat_eng = [constants.PRODUCT_COLUMN, constants.LABEL_COLUMN,
                                               constants.TRANSACTION_DATE_COLUMN]

        modified_data = self.train_data.drop(columns=columns_not_to_consider_in_feat_eng)
        process_features = Transform(modified_data, constants.USER_COLUM, "Modified-Data").identify_columns_type()

        categorical_columns = process_features.categorical_columns
        numerical_columns = process_features.numerical_columns
        embedding_columns = process_features.embedding_columns
        default_columns = [constants.USER_COLUM, constants.PRODUCT_COLUMN, constants.LABEL_COLUMN, constants.TRANSACTION_DATE_COLUMN]

        selected_columns_df = self.train_data[default_columns+categorical_columns+numerical_columns+embedding_columns]

        # Splitting user and product datasets columns
        user_data_columns_considered =  list(set(self.user_data.columns).intersection(selected_columns_df.columns))
        user_data_columns_considered.remove(constants.USER_COLUM)
        product_data_columns_considered = list(set(self.product_data.columns).intersection(selected_columns_df.columns))
        product_data_columns_considered.remove(constants.PRODUCT_COLUMN)

        # Fitting to LibRecommender Data Info Model
        sparse_col = categorical_columns+ embedding_columns # sparse column for now we just added all columns
        dense_col =  numerical_columns   # Numerical columns
        user_col = user_data_columns_considered
        item_col = product_data_columns_considered

        self.fitted_train_data, self.fitted_data_info = DatasetFeat.build_trainset(self.train_data, user_col, item_col, sparse_col, dense_col)
        self.fitted_eval_data = DatasetFeat.build_evalset(self.eval_data)
        self.test_data = DatasetFeat.build_testset(self.test_data)

        self.__remap_output()

        print("\n\n Data Info Model \n\n", self.fitted_data_info)

        return self

    def __remap_input(self):
        """
        Remap the input columns.

        Returns:
        - None
        """
        transaction_input_mapping={constants.REAS_USER_ID_COLUMN: constants.USER_COLUM,
                                   constants.REAS_PRODUCT_ID_COLUMN: constants.PRODUCT_COLUMN,
                                   constants.REAS_TRANSACTION_DATE_COLUMN: constants.TRANSACTION_DATE_COLUMN}
        self.transaction_data.rename(columns=transaction_input_mapping, inplace=True)
        user_input_mapping ={constants.REAS_USER_ID_COLUMN : constants.USER_COLUM}
        self.user_data.rename(columns=user_input_mapping, inplace=True)
        product_input_mapping = {constants.REAS_PRODUCT_ID_COLUMN: constants.PRODUCT_COLUMN}
        self.product_data.rename(columns = product_input_mapping, inplace=True)

    def __remap_output(self):
        """
        Remap the output columns.

        Returns:
        - None
        """
        transaction_input_mapping={constants.USER_COLUM: constants.REAS_USER_ID_COLUMN,
                                   constants.PRODUCT_COLUMN: constants.REAS_PRODUCT_ID_COLUMN,
                                   constants.TRANSACTION_DATE_COLUMN: constants.REAS_TRANSACTION_DATE_COLUMN}
        self.transaction_data.rename(columns=transaction_input_mapping, inplace=True)
        user_input_mapping ={constants.USER_COLUM: constants.REAS_USER_ID_COLUMN}
        self.user_data.rename(columns=user_input_mapping, inplace=True)
        product_input_mapping = {constants.PRODUCT_COLUMN: constants.REAS_PRODUCT_ID_COLUMN}
        self.product_data.rename(columns = product_input_mapping, inplace=True)
        self.transaction_data = self.transaction_data[[constants.REAS_USER_ID_COLUMN, constants.REAS_PRODUCT_ID_COLUMN, constants.REAS_TRANSACTION_DATE_COLUMN]]



if __name__ == '__main__':
    user_dataset = pd.read_csv('/Users/deepan-11678/Desktop/Datasets_From_Trainee/processed_users.csv')
    # user_dataset.drop(columns='user_name', inplace=True)
    user_dataset.rename(columns={'user_id':'reas_user_id'}, inplace=True)
    print(user_dataset.columns)
    transaction_data = pd.read_csv('/Users/deepan-11678/Desktop/Datasets_From_Trainee/processd_rating.csv')
    transaction_data.rename(columns={'user_id':'reas_user_id', 'product_id':'reas_product_id','bought': constants.REAS_TRANSACTION_DATE_COLUMN}, inplace=True)
    print(transaction_data.columns)
    product_data = pd.read_csv('/Users/deepan-11678/Desktop/Datasets_From_Trainee/processed_products.csv')
    product_data.rename(columns={'product_id': constants.REAS_PRODUCT_ID_COLUMN}, inplace=True)
    print(product_data.columns)
    obj = Builder(transaction_data, user_dataset, product_data)
    obj.fit()



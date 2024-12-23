import itertools
import random

import pandas as pd
from libreco.algorithms import WideDeep
from libreco.data import random_split, DatasetFeat
from libreco.evaluation import evaluate
from libreco.tfops import tf

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.operations.transform import Transform

from src.PurchaseAnalytics.reas_new.core.utils.converter import convert_tuple_to_dataframe, InputProcessor
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput
from src.PurchaseAnalytics.reas_new.core.commons.custom_loader import custom_loader
from src.PurchaseAnalytics.reas_new.core.commons.custom_saver import custom_saver


class WideAndDeepModel(Abstract):
    def __init__(self):
        self.model = None
        self.model_params = None
        self.data_info = None
        self.hyperparams = None
        self.pre_processed_data = None
        self.user_col = []
        self.item_col = []
        self.dense_col = []
        self.sparse_col = []

    def pre_process(self, processed_input: InputProcessor,
                    splitted_input: SplittedInput):
        """
        Pre-process input data for model training.

        Parameters:
        processed_input (InputProcessor): An object containing processed input data.
        splitted_input (SplittedInput): An object containing split input data for training and testing.

        Returns:
        self: The instance with pre-processed data.
        """

        transaction_data = splitted_input.first_buy.train_split.transaction_data
        transaction_data['label'] = 1
        user_data = splitted_input.first_buy.train_split.user_data
        product_data = splitted_input.first_buy.train_split.product_data
        user_unique_column = processed_input.get_user().get_unique_column()
        product_unique_column = processed_input.get_product().get_unique_column()
        user_transformation = Transform(user_data, user_unique_column,
                                        '').identify_columns_type()
        item_transformation = Transform(product_data, product_unique_column,
                                        '').identify_columns_type()

        self.user_col = user_transformation.categorical_columns + user_transformation.embedding_columns + user_transformation.numerical_columns
        self.item_col = item_transformation.categorical_columns + item_transformation.embedding_columns + item_transformation.numerical_columns
        self.sparse_col = (self.user_col + self.item_col)
        self.dense_col = user_transformation.numerical_columns + item_transformation.numerical_columns

        data = transaction_data.merge(user_transformation.df, on=user_unique_column).merge(item_transformation.df,
                                                                                           on=product_unique_column)
        data.rename(columns={user_unique_column: 'user', product_unique_column: 'item'}, inplace=True)
        self.pre_processed_data = data
        return  self

    def train(
            self,
            processed_input: InputProcessor,
            splitted_input: SplittedInput
    ):
        """
        Train the WideAndDeep model.

        Parameters:
        processed_input (InputProcessor): An object containing processed input data.
        splitted_input (SplittedInput): An object containing split input data for training and testing.

        Returns:
        self: The instance with the trained model.
        """
        train_data, test_data = random_split(self.pre_processed_data, test_size=.2, seed=42, filter_unknown=False)
        train_data, self.data_info = DatasetFeat.build_trainset(train_data, self.user_col, self.item_col,
                                                                self.sparse_col)
        test_data = DatasetFeat.build_testset(test_data)

        (score, hyperparams, self.model) = max(
            WideAndDeepModel.random_search(train_data, test_data, self.data_info, num_epochs=5,
                                           num_samples=2), key=lambda x: x[0])

        print(f'\nBest hyperparams: {hyperparams}, \nPrecision score: {score}')
        self.model_params = custom_saver(self.model)
        return self

    def retrain(self, reas_id, transaction_data: pd.DataFrame, user_data: pd.DataFrame, product_data: pd.DataFrame,
                column_info, num_epochs=5):
        """
        Retrain the WideAndDeep model with new data.

        Parameters:
        reas_id (int): Unique identifier for the reason code.
        transaction_data (pd.DataFrame): DataFrame containing transaction data.
        user_data (pd.DataFrame): DataFrame containing user data.
        product_data (pd.DataFrame): DataFrame containing product data.
        column_info (dict): Dictionary containing column information for user and product data.
        num_epochs (int, optional): Number of training epochs. Defaults to 5.

        Returns:
        self: The instance with the retrained model.
        """
        user_transformation = Transform(reas_id, user_data, column_info['user']['unique_column'],
                                        '').identify_columns_type()
        item_transformation = Transform(reas_id, product_data, column_info['product']['unique_column'],
                                        '').identify_columns_type()

        user_col = user_transformation.categorical_columns + user_transformation.embedding_columns + user_transformation.numerical_columns
        item_col = item_transformation.categorical_columns + item_transformation.embedding_columns + item_transformation.numerical_columns
        sparse_col = user_transformation.categorical_columns + user_transformation.embedding_columns + item_transformation.categorical_columns + item_transformation.embedding_columns
        dense_col = user_transformation.numerical_columns + item_transformation.numerical_columns

        data = transaction_data.merge(user_data, on=column_info['user']['unique_column']).merge(product_data, on=
        column_info['product']['unique_column'])
        data.rename(
            columns={column_info['user']['unique_column']: 'user', column_info['product']['unique_column']: 'item',
                     column_info['transaction']['label_column']: 'label'}, inplace=True)

        train_data, eval_data, test_data = random_split(data, multi_ratios=[0.8, 0.1, 0.1], seed=42)
        train_data, self.data_info = DatasetFeat.build_trainset(train_data, user_col, item_col, sparse_col, dense_col)
        eval_data = DatasetFeat.build_evalset(eval_data)
        test_data = DatasetFeat.build_testset(test_data)

        model = WideDeep(
            task="ranking",
            data_info=self.data_info,
            n_epochs=num_epochs,
            **self.hyperparams
        )
        model.fit(
            train_data,
            neg_sampling=True,  # perform negative sampling on training and eval data
            verbose=2,
            shuffle=True,
            eval_data=eval_data,
            metrics=["loss", "roc_auc", "precision", "recall", "ndcg"],
        )
        eval_results = evaluate(
            model=model,
            data=test_data,
            neg_sampling=True,  # perform negative sampling on test data
            metrics=["loss", "roc_auc", "precision", "recall", "ndcg"],
        )
        print(eval_results)
        self.model = model
        self.model_params = custom_saver(self.model)
        return self

    def predict(self, prediction_input: PredictionInput, num_recommendations=3):
        """
        Generate predictions using the trained model.

        Parameters:
        prediction_input (PredictionInput): An object containing the input data for prediction.
        num_recommendations (int, optional): Number of recommendations to generate. Defaults to 3.

        Returns:
        pd.DataFrame: DataFrame containing the recommendations.
        """
        user_id = prediction_input.get_user_id()
        user_features = prediction_input.get_user_features()
        tf.reset_default_graph()
        loaded_model = custom_loader('WideDeep', self.model_params, self.data_info)
        recommendations = {user: loaded_model.recommend_user(user=user, user_feats=feature, n_rec=2) for user,
        feature in
                           zip(user_id, user_features)}
        recommendations = {list(item.keys())[0]: list(item.values())[0] for item in recommendations.values()}
        recommendation_result = convert_tuple_to_dataframe(recommendations)
        return recommendation_result

    @staticmethod
    def random_search(train_data, test_data, data_info, num_epochs=5, num_samples=5):
        """
        Perform random search to find the best hyperparameters.

        Parameters:
        train_data: Training data.
        test_data: Testing data.
        data_info: Information about the data.
        num_epochs (int, optional): Number of training epochs. Defaults to 5.
        num_samples (int, optional): Number of samples to try. Defaults to 5.

        Yields:
        tuple: A tuple containing precision score, hyperparameters, and the trained model.
        """
        def sample_hyperparameters():
            while True:
                yield {
                    'embed_size': random.choice([16, 32]),
                    'lr': {"wide": random.choice([0.01, 0.1]),
                           "deep": random.choice([1e-4, 1e-5])},
                    'batch_size': random.choice([256, 1024, 2048]),
                    'hidden_units': random.choice([(128, 64, 32), (64, 32, 16)])
                }

        for hyperparams in itertools.islice(sample_hyperparameters(), num_samples):
            tf.compat.v1.reset_default_graph()
            model = WideDeep(
                task="ranking",
                data_info=data_info,
                n_epochs=num_epochs,
                **hyperparams
            )
            model.fit(
                train_data,
                neg_sampling=True,  # perform negative sampling on training and eval data
                verbose=2,
                shuffle=True,
                # eval_data=eval_data,
                metrics=["loss", "roc_auc", "precision", "recall", "ndcg"],
            )
            eval_results = evaluate(
                model=model,
                data=test_data,
                k=2,
                neg_sampling=True,  # perform negative sampling on test data
                metrics=["loss", "roc_auc", "precision", "recall", "ndcg"],
            )
            print(eval_results)
            yield eval_results['precision'], hyperparams, model

    def __getstate__(self):
        """
        Get the state to be pickled, excluding the model.

        Returns:
            dict: A dictionary representing the object's state with the 'model' attribute set to None.
        """
        # Exclude the model when pickling because it will show pickling error _RThreadLock exception
        state = self.__dict__.copy()
        state['model'] = None
        return state

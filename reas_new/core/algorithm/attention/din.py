"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   19/12/23

"""
import itertools
import random

from libreco.algorithms import DIN
from libreco.data import random_split, DatasetFeat
from libreco.evaluation import evaluate
from libreco.tfops import tf

from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.utils import constants


from src.PurchaseAnalytics.reas_new.core.utils.converter import InputProcessor, convert_tuple_to_dataframe
from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger
from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.data.splitted_input import SplittedInput
from src.PurchaseAnalytics.reas_new.core.operations.transform import Transform
from src.PurchaseAnalytics.reas_new.core.commons.custom_loader import custom_loader
from src.PurchaseAnalytics.reas_new.core.commons.custom_saver import custom_saver




logger = ReasLogger("MultiModel Logger")


class DeepInterestNetwork(Abstract):
    def __init__(self):
        """
            Initializes the DeepInterestNetwork class.

            This method sets up the initial state of the DeepInterestNetwork instance, including
            setting the model to None, initializing model parameters, data information, and user-related
            and item-related columns as empty lists.
            """
        self.model = None
        self.model_params = None
        self.data_info = None
        self.training_users = None
        self.pre_processed_data = None
        self.user_col = []
        self.item_col= []
        self.dense_col =[]
        self.sparse_col=[]

    def pre_process(self, processed_input: InputProcessor, splitted_input: SplittedInput):
        """
            Pre-processes input data for training.

            This method processes the input data, identifies the column types for users and items,
            and merges transaction data with user and product data. It also prepares the pre-processed
            data for model training.

            Args:
                processed_input (InputProcessor): An instance of InputProcessor containing input processing methods.
                splitted_input (SplittedInput): An instance of SplittedInput containing split input data.

            Returns:
                self: The instance of the DeepInterestNetwork class with pre-processed data.
            """
        transaction_data = splitted_input.next_buy.train_split.transaction_data
        transaction_data['label'] = 1
        user_data = splitted_input.next_buy.train_split.user_data
        product_data = splitted_input.next_buy.train_split.product_data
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
        return self


    def train(
            self,
            processed_input: InputProcessor,
            splitted_input: SplittedInput
    ):
        """
            Trains the DeepInterestNetwork model.

            This method splits the pre-processed data into training and testing sets, builds the train and test
            datasets, performs a random search for hyperparameter tuning, and trains the model with the best
            hyperparameters found.

            Args:
                processed_input (InputProcessor): An instance of InputProcessor containing input processing methods.
                splitted_input (SplittedInput): An instance of SplittedInput containing split input data.

            Returns:
                self: The instance of the DeepInterestNetwork class with the trained model and model parameters.
            """
        train_data, test_data = random_split(self.pre_processed_data, multi_ratios=[0.8, 0.2], seed=42)

        train_data, self.data_info = DatasetFeat.build_trainset(train_data, self.user_col, self.item_col, self.sparse_col)

        test_data = DatasetFeat.build_testset(test_data)

        (score, hyperparams, self.model) = max(
            DeepInterestNetwork.random_search(train_data, test_data, self.data_info, num_epochs=5,
                                              num_samples=1), key=lambda x: x[0])

        print(f'\nBest hyperparams: {hyperparams}, \nPrecision score: {score}')
        self.model_params = custom_saver(self.model)
        self.training_users = list(splitted_input.next_buy.train_split.user_data[
                                       constants.REAS_USER_ID_COLUMN].unique())
        return self

    def retrain(self):
        """
            Retrains the DeepInterestNetwork model.

            This method retrains the model using the pre-processed data and the same procedures as the `train` method.

            Returns:
                self: The instance of the DeepInterestNetwork class with the retrained model.
            """
        return self.train()

    def predict(
            self,
            prediction_input: PredictionInput,
            num_recommendations: int = constants.DIN_RECOMMENDATION_COUNT
    ):
        """
            Predicts recommendations for users.

            This method loads the trained model, performs predictions for the given users, and returns the recommendations
            in a DataFrame.

            Args:
                prediction_input (PredictionInput): An instance of PredictionInput containing user IDs, user features, and purchase sequences.
                num_recommendations (int, optional): The number of recommendations to generate for each user. Defaults to constants.DIN_RECOMMENDATION_COUNT.

            Returns:
                DataFrame: A DataFrame containing the recommendation results.
            """
        user_id = prediction_input.get_user_id()
        user_features = prediction_input.get_user_features()
        user_seq = prediction_input.get_purchase_sequence()
        tf.reset_default_graph()
        loaded_model = custom_loader('DIN', self.model_params, self.data_info)
        tf.compat.v1.reset_default_graph()
        recommendations = {
            user: loaded_model.recommend_user(user=user, n_rec=2)
            if user in self.training_users else loaded_model.recommend_user(
                user=user, n_rec=2,
                user_feats=feature)
            for user, feature in zip(user_id, user_features)}
        print(f"recommendations - {recommendations}")
        recommendations = [inner_dict[key].tolist() for key, inner_dict in recommendations.items()]
        return recommendations

    def predict_with_probability(self, user_ids: list, recommendations: list[list]):
        tf.reset_default_graph()
        loaded_model = custom_loader('DIN', self.model_params, self.data_info)
        tf.compat.v1.reset_default_graph()
        result = []
        for user_id, recommendations in zip(user_ids, recommendations):
            user = [str(user_id) for _ in range(len(recommendations))]
            res = loaded_model.predict(user, recommendations)
            result.append(dict(zip(recommendations, res)))
            print(f" din results user - {user} recommended products - {recommendations} \n results - {res}")
        return result

    @staticmethod
    def random_search(train_data, test_data, data_info, num_epochs=5, num_samples=50):
        """
            Performs random search for hyperparameter tuning.

            This method generates random hyperparameters, trains a model with each set of hyperparameters,
            evaluates the model, and yields the precision score, hyperparameters, and model for each iteration.

            Args:
                train_data: The training data.
                test_data: The testing data.
                data_info: Information about the data, including feature details.
                num_epochs (int, optional): The number of epochs to train each model. Defaults to 5.
                num_samples (int, optional): The number of random hyperparameter samples to generate. Defaults to 50.

            Yields:
                tuple: A tuple containing the precision score, hyperparameters, and trained model for each iteration.
            """
        def sample_hyperparameters():
            while True:
                yield {
                    'embed_size': random.choice([16, 32]),
                    'lr': random.choice([0.1, 0.01, 0.001]),
                    'epsilon': random.choice([1e-5, 1e-6, 1e-7]),
                    'batch_size': random.choice([128, 256, 512]),
                    'num_neg': random.choice([1, 2, 3]),
                    'use_bn': random.choice([True, False]),
                    'hidden_units': random.choice([(128, 64, 32), (64, 32, 16)]),
                    'recent_num': random.choice([2, 5, 10]),
                }

        for hyperparams in itertools.islice(sample_hyperparameters(), num_samples):
            tf.compat.v1.reset_default_graph()
            model = DIN(
                task="ranking",
                data_info=data_info,
                n_epochs=num_epochs,
                loss_type="focal",
                **hyperparams
            )
            model.fit(
                train_data,
                neg_sampling=True,  # perform negative sampling on training and eval data
                verbose=2,
                shuffle=True,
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
        Gets the state of the object to be pickled, excluding the model.

        This method returns a dictionary representing the object's state with the 'model' attribute set to None,
        which is useful for avoiding pickling errors.

        Returns:
            dict: A dictionary representing the object's state with the 'model' attribute set to None.
        """
        # Exclude the model when pickling because it will show pickling error _RThreadLock exception
        state = self.__dict__.copy()
        state['model'] = None
        return state

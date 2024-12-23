import pandas as pd
from src.PurchaseAnalytics.reas_new.core.algorithm.abstract import Abstract
from src.PurchaseAnalytics.reas_new.core.algorithm.factorisation_machine.light_fm.base_processor import LightFMPreprocess
from src.PurchaseAnalytics.reas_new.core.algorithm.factorisation_machine.light_fm.new_light_fm import Light_FM


class LightFM(Abstract):

    def __init__(self):
        super().__init__()
        self.reas_lightfm_model = None
        self.user_features = []
        self.encoder = None
        self.scaler = None

    def pre_process(self):
        """
                Pre-processes data before training.

                This method can be overridden by subclasses for custom pre-processing steps.
                """
        pass

    def train(self, user_dataset, product_dataset, transaction_dataset):
        """
        Trains the LightFM model.

        Parameters:
        - user_dataset: DataFrame, the dataset containing user information.
        - product_dataset: DataFrame, the dataset containing product information.
        - transaction_dataset: DataFrame, the dataset containing transaction information.
        - column_info: dict, a dictionary containing information about columns.
        - base_process: bool, whether to perform base processing on the data (default is True).
        """
        preprocessor_obj = LightFMPreprocess(user_df=user_dataset.copy(), product_df=product_dataset.copy())
        user_df, item_df, freq_encoders, scalers = preprocessor_obj.get_preprocessed_training_input()
        self.encoder = freq_encoders
        self.scaler = scalers
        model = Light_FM(td_uid_column='reas_user_id', td_pid_column='reas_product_id', ud_uid_column='reas_user_id', pd_pid_column='reas_product_id')
        model.fit(user_df, item_df, transaction_dataset)
        self.reas_lightfm_model = model
        self.user_features = user_df.columns.to_list()
        return self

    def retrain(self, user_dataset, product_dataset, transaction_dataset, column_info, base_process=True):
        pass

    def predict(self, user_id, user_features=None, existing=True):
        """
        Predicts recommendations for a user.

        Parameters:
        - user_id: str or int, the ID of the user for whom recommendations are to be made.
        - user_features: array-like, optional, user features to be used in prediction (default is None).
        - existing: bool, whether the user is an existing user (default is True).

        Returns:
        - predictions: array-like, predicted recommendations for the user.
        """
        prediction_data = pd.DataFrame(user_features)
        prediction_data['reas_user_id'] = user_id
        if len(prediction_data.columns.to_list()) != (len(self.user_features) + 1):
            prediction_data = self.convert_input_into_user_features(prediction_data)
        preprocess_obj = LightFMPreprocess(user_df=prediction_data)
        prediction_input_df = preprocess_obj.get_preprocessed_prediction_input(self.encoder, self.scaler)
        prediction_input_df['reas_user_id'] = prediction_input_df['reas_user_id'].astype(str)
        prediction_input = []
        for idx, row in prediction_input_df.iterrows():
            # Find the user column dynamically and exclude it from the features list
            features = row.drop('reas_user_id').tolist()  # Drop the 'user' column and collect the rest
            prediction_input.append({'user': row['reas_user_id'], 'features': features})
        prediction_results = self.reas_lightfm_model.predict(prediction_input=prediction_input, top_k=3)
        return prediction_results

    def convert_input_into_user_features(self, df):
        prediction_features = df.columns.to_list()
        prediction_features.remove('reas_user_id')
        columns_need_to_drop = []
        for feature in prediction_features:
            if feature not in self.user_features:
                columns_need_to_drop.append(feature)
        df.drop(columns=columns_need_to_drop, inplace=True)
        for col in self.user_features:
            if col not in df.columns:
                df[col] = 0
        return df

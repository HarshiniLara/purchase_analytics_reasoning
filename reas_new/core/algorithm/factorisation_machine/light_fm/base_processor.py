"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   08/07/23
"""
from sklearn.preprocessing import MinMaxScaler
import pandas as pd


class LightFMPreprocess:
    def __init__(self,
                 user_df: pd.DataFrame = pd.DataFrame(),
                 product_df: pd.DataFrame = pd.DataFrame()):
        self.user_df = user_df
        self.product_df = product_df

    def get_preprocessed_training_input(self):
        user_processed_df, freq_encoders, scalers = self.encode_and_normalize_data("reas_user_id", self.user_df)
        item_processed_df, _, _ = self.encode_and_normalize_data("reas_product_id", self.product_df)
        return user_processed_df, item_processed_df, freq_encoders, scalers

    def get_preprocessed_prediction_input(self, encoder, scaler):
        self.transform_for_prediction(user_id_column='reas_user_id', freq_encoders=encoder, scalers=scaler)

        return self.user_df

    def transform_for_prediction(self, user_id_column, freq_encoders, scalers):

        categorical_columns = self.user_df.select_dtypes(include=['object']).columns.tolist()
        numerical_columns = self.user_df.select_dtypes(include=['number']).columns.tolist()

        # Remove 'user_id' from numerical columns if it's there (since it's an identifier)
        numerical_columns = [col for col in numerical_columns if col != user_id_column]

        # Apply frequency encoding using the stored frequency encoders
        for col in categorical_columns:
            if col in freq_encoders:
                self.user_df[col] = self.user_df[col].map(freq_encoders[col]).fillna(
                    0)  # Use .fillna(0) to handle unseen categories

        # Apply normalization using the stored scalers
        for col in numerical_columns:
            if col in scalers:
                self.user_df[[col]] = scalers[col].transform(self.user_df[[col]])  # Use the respective scaler for each column

        # Concatenate the identifier column ('user_id') with the transformed columns
        self.user_df = pd.concat([self.user_df[user_id_column], self.user_df[categorical_columns + numerical_columns]], axis=1)
        self.user_df.fillna(0, inplace=True)

    def encode_and_normalize_data(self, col_name, df):
        # Function to perform frequency encoding on categorical columns
        def frequency_encode(df, categorical_columns):
            freq_encoders = {}
            for col in categorical_columns:
                frequencies = df[col].value_counts(dropna=True).to_dict()
                df[col] = df[col].map(frequencies)
                freq_encoders[col] = frequencies
            return df, freq_encoders

        # Function to normalize each numerical column with its own MinMaxScaler
        def normalize_numerical(df, numerical_columns):
            scalers = {}
            for col in numerical_columns:
                scaler = MinMaxScaler()
                df[[col]] = scaler.fit_transform(df[[col]])  # Fit and transform the column separately
                scalers[col] = scaler  # Store the scaler for later use
            return df, scalers

        # Identify numerical and categorical columns automatically
        categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        numerical_columns = df.select_dtypes(include=['number']).columns.tolist()

        # Remove 'user_id' from numerical columns if it's there (since it's an identifier)
        numerical_columns = [col for col in numerical_columns if col != col_name]

        # Apply frequency encoding and normalization
        df_encoded, freq_encoders = frequency_encode(df, categorical_columns)
        df_normalized, scalers = normalize_numerical(df_encoded, numerical_columns)

        # Concatenate the identifier (user_id) with the encoded and normalized columns
        # df_final = pd.concat([df[col_name], df_normalized], axis=1)
        df_normalized.fillna(0, inplace=True)

        # Return the final DataFrame along with the frequency encoders and scalers for future use
        return df_normalized, freq_encoders, scalers

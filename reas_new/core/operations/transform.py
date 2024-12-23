"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   19/10/23

"""

import traceback

import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler

from src.PurchaseAnalytics.reas_new.core.utils.logger import ReasLogger

logger = ReasLogger(class_name='FeatureTransformation')


class Transform:

    def __init__(self, df, unique_column, action_for):
        """
        A class to perform feature transformation on a DataFrame.

        Attributes:
        df (pd.DataFrame): The DataFrame to be transformed.
        unique_column (str): The name of the unique identifier column.
        action_for (str): Description of the action for which transformation is performed.
        categorical_columns (list): List of categorical column names.
        numerical_columns (list): List of numerical column names.
        date_columns (list): List of date column names.
        duplicate_columns (list): List of duplicate column names.
        redundant_columns (list): List of redundant column names.
        embedding_columns (list): List of embedding column names.
        id_col (list): List of column names containing unique identifiers.
        feature_csr_matrix (csr_matrix): Compressed Sparse Row matrix of features.
        """
        self.df = df
        self.unique_column = unique_column
        self.action_for = action_for
        self.categorical_columns = []
        self.numerical_columns = []
        self.date_columns = []
        self.duplicate_columns = []
        self.redundant_columns = []
        self.embedding_columns = []
        self.id_col = []
        self.feature_csr_matrix = None

    def get_processed_features(self):
        """
        Perform feature transformation and return the processed DataFrame.

        Returns:
        pd.DataFrame: Processed DataFrame after feature transformation.
        """
        try:
            self.df.reset_index(drop=True, inplace=True)
            self.drop_duplicate_columns().get_column_description().remove_redundant_columns().impute_sparse_columns().construct_features()
            return self.df
        except Exception as e:
            logger.exception(
                "{0} :: <-------------------------- {1} :: Exception in Feature Transformation :: {2}-------------------------->".format(
                    "reas", self.action_for, e))
            logger.exception(traceback.print_stack())

    def identify_columns_type(self):
        """
        Identify the type of each column in the DataFrame.

        Returns:
        Transform: The Transform object with identified column types.
        """
        try:
            return self
        except Exception as e:
            logger.exception(
                "{0} :: <-------------------------- {1} :: Exception in Feature Transformation :: {2}-------------------------->".format(
                    "reas_id", self.action_for, e))
            logger.exception(traceback.print_stack())

    def drop_duplicate_columns(self):
        """
        Drop duplicate columns and rows from the DataFrame.

        Returns:
        Transform: The Transform object after dropping duplicate columns and rows.
        """
        duplicate_columns = self.df.columns[self.df.columns.duplicated()]
        if len(duplicate_columns) > 0:
            self.df = self.df.loc[:, ~self.df.columns.duplicated()]
            self.redundant_columns = duplicate_columns.tolist()
            self.duplicate_columns = duplicate_columns.tolist()

        self.df = self.df.drop_duplicates(subset=self.unique_column)
        return self

    def get_column_description(self):
        """
        Analyze each column to determine its type and characteristics.

        Returns:
        Transform: The Transform object after analyzing column descriptions.
        """
        for col_name, col_dtype in self.df.dtypes.items():
            uniqueValues = len(pd.unique(self.df[col_name].dropna()))

            if col_name in self.redundant_columns:
                continue

            elif col_name == self.unique_column:
                continue

            elif self.is_null_presence_high(col_name, threshold=40):
                self.redundant_columns += [col_name]

            elif col_dtype == "int64":
                if self.is_low_variance_column(col_name, 40):
                    self.redundant_columns += [col_name]

                if self.is_unique_column(col_name):
                    self.id_col += [col_name]
                    self.redundant_columns += [col_name]

                else:
                    mode_score = self.get_mode_score(col_name)

                    if mode_score >= 80:
                        self.categorical_columns += [col_name]
                    else:
                        self.numerical_columns += [col_name]

            elif col_dtype in ["float64", "float"]:

                if self.is_mode_score_high(col_name, 0.8):
                    self.redundant_columns += [col_name]
                else:
                    self.numerical_columns += [col_name]


            elif col_name == "datetime64[ns]":
                self.date_columns += col_name

            else:
                mode_score = self.get_mode_score(col_name)
                if mode_score >= 60 and len(self.df[col_name].unique()) != 1:
                    self.categorical_columns += [col_name]
                elif self.is_description_column(col_name):
                    self.embedding_columns += [col_name]
                else:
                    self.redundant_columns += [col_name]
        return self

    def is_null_presence_high(self, col_name, threshold):
        """
        Check if null presence in a column is high.

        Args:
        col_name (str): Name of the column.
        threshold (int): Threshold percentage for null presence.

        Returns:
        bool: True if null presence is high, False otherwise.
        """
        null_percentage = self.df[col_name].isnull().mean() * 100
        if null_percentage > threshold:
            return True
        else:
            return False

    def is_low_variance_column(self, col_name, threshold):
        """
        Check if a column has low variance.

        Args:
        - col_name (str): The name of the column.
        - threshold (int): The threshold for variance.

        Returns:
        - bool: True if the column has low variance, False otherwise.
        """
        normalized_column = (self.df[col_name] - self.df[col_name].mean()) / self.df[col_name].std()
        column_variance = normalized_column.var()

        if column_variance <= threshold:
            return True
        else:
            return False

    def is_unique_column(self, col_name):
        """
        Check if a column is unique.

        Args:
        - col_name (str): The name of the column.

        Returns:
        - bool: True if the column is unique, False otherwise.
        """
        if len(self.df[col_name].astype(str).str.len().unique()) == 1 and len(
                self.df[col_name].astype(str).unique()[0]) > 8:
            return True
        else:
            return False

    def has_only_one_unique_value(self, col_name):
        """
        Check if a column has only one unique value.

        Args:
        - col_name (str): The name of the column.

        Returns:
        - bool: True if the column has only one unique value, False otherwise.
        """
        if len(self.df[col_name].unique()) == 1:
            return True
        else:
            return False

    def is_mode_score_high(self, col_name, mode_threshold):
        """
        Check if the mode score of a column is high.

        Args:
        - col_name (str): The name of the column.
        - mode_threshold (float): The threshold for mode score.

        Returns:
        - bool: True if the mode score is high, False otherwise.
        """
        unique_count = len(self.df[col_name].unique())
        row_count = self.df.shape[0]
        if unique_count >= mode_threshold * row_count:
            return True
        return False

    def get_mode_score(self, col_name):
        """
        Calculate the mode score of a column.

        Args:
        - col_name (str): The name of the column.

        Returns:
        - float: The mode score of the column.
        """
        unique_count = len(self.df[col_name].unique())
        row_count = self.df.shape[0]
        mode_score = (row_count - unique_count) * 100 / row_count
        return mode_score

    def remove_redundant_columns(self):
        """
        Remove redundant columns from the DataFrame.

        Returns:
        - Transform: The Transform object itself.
        """
        if len(self.redundant_columns) > 0:
            self.df.drop(columns=self.redundant_columns, axis=1, inplace=True)
            self.categorical_columns = list(set(self.categorical_columns) - set(self.redundant_columns))
            self.numerical_columns = list(set(self.numerical_columns) - set(self.redundant_columns))
            self.embedding_columns = list(set(self.embedding_columns) - set(self.redundant_columns))
            return self
        return self

    def impute_sparse_columns(self):
        """
        Impute sparse columns in the DataFrame.

        Returns:
        - Transform: The Transform object itself.
        """
        for col in self.numerical_columns:
            self.df[col].fillna(self.df[col].mean(), inplace=True)

        for col in (self.categorical_columns or self.date_columns):
            self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        for col in self.embedding_columns:
            self.df[col].fillna('missing', inplace=True)
        return self

    def get_unique_words_count(self, col_name):
        """
        Get the count of unique words in a column.

        Args:
        - col_name (str): The name of the column.

        Returns:
        - int: The count of unique words.
        """
        if self.df[col_name].dtype == 'object' or self.df[col_name].dtype == 'category':
            unique_word_counts = self.df[col_name][0].str.split().apply(set).apply(len)
            return unique_word_counts
        else:
            unique_word_counts = 0
            return unique_word_counts

    def is_description_column(self, col_name):
        """
        Check if a column is a description column.

        Args:
        - col_name (str): The name of the column.

        Returns:
        - bool: True if the column is a description column, False otherwise.
        """
        description_threshold = 10  # Minimum length of text to be considered a description
        unique_word_threshold = 5  # Minimum number of unique words to be considered a description

        # Ensure the column exists in the DataFrame
        if col_name not in self.df.columns:
            return False

        # Check if the column's dtype is compatible with text data
        if self.df[col_name].dtype == 'object':
            # Check if all values in the column are strings
            if self.df[col_name].apply(lambda x: isinstance(x, str)).all():
                # Use vectorized operations for efficiency
                text_column = self.df[col_name].astype(str)
                lengths = text_column.str.len()
                unique_word_counts = text_column.str.split().apply(set).apply(len)

                # Check if any values in the column meet the criteria
                return (lengths > description_threshold).any() and (unique_word_counts > unique_word_threshold).any()

        return False

    def construct_features(self):
        """
       Construct features from the DataFrame.

       Returns:
       - Transform: The Transform object itself.
       """
        selected_categorical_df = self.df[[self.unique_column] + self.categorical_columns]
        selected_numerical_df = self.df[[self.unique_column] + self.numerical_columns]
        cat_encoded_df = self.encode_categorical_columns(selected_categorical_df)

        self.df = pd.merge(cat_encoded_df, selected_numerical_df, left_on=self.unique_column, right_on=self.unique_column,
                           how='left')

        try:
            features = self.df.drop(self.unique_column, axis=1)
            scaler = MinMaxScaler()
            scaled_features = scaler.fit_transform(features)
            scaled_features = pd.DataFrame(scaled_features, columns=features.columns)
            self.df = pd.concat([self.df[[self.unique_column]], scaled_features], axis=1)
        except Exception:
            pass

        self.df = self.df.drop_duplicates(subset=self.unique_column)
        self.df = self.df.fillna(0)
        return self

    def encode_embedding_columns(self, df):
        """
        Encode embedding columns in the DataFrame.

        Args:
        - df (pd.DataFrame): The DataFrame containing embedding columns.

        Returns:
        - pd.DataFrame: The DataFrame with encoded embedding columns.
        """
        if len(self.embedding_columns) > 0:
            model = self.load_embedding_model()
            embedded_concat_df = self.generate_embeddings(df, model, self.embedding_columns)
            embedded_concat_df = embedded_concat_df.drop(columns=self.embedding_columns)

            return embedded_concat_df
        else:
            return df

    def generate_embeddings(self, df, model, embedding_columns):
        """
        Generate embeddings for embedding columns.

        Args:
        - df (pd.DataFrame): The DataFrame containing embedding columns.
        - model: The embedding model.
        - embedding_columns (list): List of embedding column names.

        Returns:
        - pd.DataFrame: The DataFrame with generated embeddings.
        """
        for col in embedding_columns:
            embeddings = model.encode(df[col].tolist(), convert_to_tensor=True)
            expanded_embeddings = pd.DataFrame(embeddings.tolist(),
                                               columns=[f'{col}_embedding_{i}' for i in range(embeddings.shape[1])])
            df = pd.concat([df, expanded_embeddings], axis=1)
        return df

    def load_embedding_model(self):
        """
        Load the embedding model.

        Returns:
        - model: The loaded embedding model.
        """
        model = SentenceTransformer('/home/sas/saved/big_models/SentenceTransformer_all_MiniLM_L6_v2')
        return model

    def encode_categorical_columns(self, df):
        """
        Encode non-numeric categorical columns in the DataFrame using Label Encoding.

        Args:
        - df (pd.DataFrame): The DataFrame containing categorical columns.

        Returns:
        - pd.DataFrame: The DataFrame with encoded categorical columns.
        """
        for col in self.categorical_columns:
            freq_encoding = df[col].value_counts(normalize=True)
            df[col] = df[col].map(freq_encoding)
        return df


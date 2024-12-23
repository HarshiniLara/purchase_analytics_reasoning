import logging
from ast import literal_eval

import pandas as pd
from time import time

from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.preprocessor.text_categorizer import \
    Text_Categorizer
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.utils.nmm_config import \
    NMM_CONFIG
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.utils.nmm_utils import \
    NMM_Utils
from src.PurchaseAnalytics.reas.recommendation.bilateral_recommendation.features.match_making.network_matchmaking.zos_objects.atomic_files import \
    Atomic_Files
from ..utils.nmm_constants import Network_Matchmaking_Constants as CONST


class Entities_Preprocessor:
    """
        Steps:
            1. Filter Entity columns
                i.  Drop columns with more Null values
                ii. Drop constant value columns
                iii.Drop all unique values ( if the column is not a text column and unique count > 90%)
            2. Preprocess Numeric Entity columns
                i.  Binning Numeric Entities
            3. Preprocess Text Entity columns
                i.  Categorize Text Entities if the column has high Cardinality
            4. Preprocess List columns (Multi-select or Multi-input)
                i.  Remove noises in list of entities
                ii. List of Numbers : Drop
                iii.List of Texts : Categorize the list of entities - L1 categorization
                iv. Make an ordered sequence if the entities demand. (Analysis needed)
    """

    def __init__(self, zg_id):
        self.zg_id = zg_id
        self.text_categorizer = Text_Categorizer()

        # self.thresh = 50  # [production : 50   testing : 10]
        self.feature_config = NMM_CONFIG()
        self.no_of_bins = 10
        self.column_drop_threshold = 1000
        self.data = pd.DataFrame()

    def __load_atomic_files(self):
        atomic_files = Atomic_Files.load(Atomic_Files, self.zg_id)
        if atomic_files is None:
            atomic_files = Atomic_Files(self.zg_id)
        self.atomic_files = atomic_files

    @staticmethod
    def convert_to_list(value):
        try:
            return literal_eval(value)
        except (ValueError, SyntaxError):
            # If parsing fails, return the value as is
            return value

    @staticmethod
    def convert_bin_to_mean_value(value):
        if isinstance(value, tuple):
            return (value[0] + value[1]) / 2
        return value

    @staticmethod
    def replace_non_numeric_with_nan(column: pd.Series):
        # Convert column to numeric (errors='coerce' will replace non-numeric values with NaN)
        numeric_values = pd.to_numeric(column, errors='coerce')

        # Check if at least 90% of values are numeric
        if numeric_values.count() / len(column) >= 0.8:
            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::::::: Numeric colum detected: {column.name}')
            return numeric_values
        else:
            return column

    @staticmethod
    def is_categorization_needed(column: pd.Series):
        return column.isna().sum() != len(column) and column.nunique() > 1

    def __process_column_types(self):
        for column in self.data.columns:
            self.data[column] = self.data[column].apply(Entities_Preprocessor.convert_to_list)

            # if any of the value is a list, make it a list column.
            if any(isinstance(value, list) for value in self.data[column]):
                logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::::::::list column detected: {column}')
                if column not in self.atomic_files.list_columns:
                    self.atomic_files.list_columns.append(column)
                    self.atomic_files.list_columns_with_categories.extend([column, column+'_category_A', column+'_category_B'])
                elif column + '_category_A' not in self.atomic_files.list_columns_with_categories:
                    self.atomic_files.list_columns_with_categories.append(column + '_category_A')
                elif column + '_category_B' not in self.atomic_files.list_columns_with_categories:
                    self.atomic_files.list_columns_with_categories.append(column + '_category_B')

            if column in self.atomic_files.list_columns:
                self.data[column] = self.data[column].apply(lambda value: [value] if not isinstance(value, list) else value)

            # if 90% of the values are numeric, change non-numeric values to nan.
            self.data[column] = self.replace_non_numeric_with_nan(self.data[column])

    def __filter_columns(self):
        filtered_column_names = NMM_Utils.filter_column_names(list(self.data.columns))
        logging.info(f'\n\n\n\nFiltered columns are: {filtered_column_names}')
        self.data = self.data[filtered_column_names]

        if len(self.data) >= self.column_drop_threshold:
            all_columns = self.data.columns
            # drop date columns.
            self.data.drop(columns=self.data.select_dtypes(include=['datetime64', 'datetime']).columns, inplace=True)
            # columns should contain at-least 10% non-null value.
            self.data.dropna(axis=1, thresh=int(len(self.data) * 0.1), inplace=True)
            # drop columns if constant value or all unique values.
            for column in self.data.columns:
                if column not in self.atomic_files.list_columns_with_categories:
                    unique_count = self.data[column].nunique()
                    if unique_count == 1 or unique_count == len(self.data):
                        logging.info(f"\n\n\nColumn {column} contains unique values or constant values.")
                        self.data.drop(column, axis=1, inplace=True)
            self.atomic_files.dropped_columns = list(set(all_columns) - set(self.data.columns))
            logging.info(f"\n\n\nDropped columns are: {self.atomic_files.dropped_columns}")
        else:
            logging.info(f"\n\n\nColumns to drop: {self.atomic_files.dropped_columns} \t Available columns : {self.data.columns}")
            self.atomic_files.dropped_columns = [one for one in self.atomic_files.dropped_columns if one in self.data.columns]
            self.data.drop(columns=self.atomic_files.dropped_columns, inplace=True)

    def __preprocess_numeric_columns(self, bulk_preprocessing):
        for col_name in self.data.select_dtypes(include=['number']).columns:
            logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Preprocessing numeric column {col_name}')
            if bulk_preprocessing:
                bins = pd.cut(self.data[col_name], bins=self.no_of_bins)
                self.data[col_name] = [(interval.left, interval.right) if not pd.isna(interval) else None for interval in bins]
                self.atomic_files.entities_numeric_bins[col_name] = self.data[col_name].dropna().unique().tolist()
                logging.info(f'\n\nNMM Entities Preprocessor::::::: {col_name} created numeric bins::: {self.atomic_files.entities_numeric_bins[col_name]}')

            else:
                def find_interval(x):
                    if pd.isna(x):
                        return None
                    for interval in self.atomic_files.entities_numeric_bins[col_name]:
                        if interval[0] <= x <= interval[1]:
                            return interval
                    if len(self.atomic_files.entities_numeric_bins[col_name]) >= 1:
                        interval_width = self.atomic_files.entities_numeric_bins[col_name][0][1] - \
                                         self.atomic_files.entities_numeric_bins[col_name][0][0]
                        new_interval = x - interval_width, x + interval_width
                        self.atomic_files.entities_numeric_bins[col_name].append(new_interval)
                        return new_interval

                if col_name in self.atomic_files.entities_numeric_bins:
                    logging.info(f'\n\nNMM Entities Preprocessor::::::: {col_name} existing numeric bins::: {self.atomic_files.entities_numeric_bins[col_name]}')
                    self.data[col_name] = self.data[col_name].apply(lambda x: find_interval(x))
                    logging.info(f'\n\nNMM Entities Preprocessor::::::: {col_name} updated numeric bins::: {self.atomic_files.entities_numeric_bins[col_name]}')
            self.data[col_name] = self.data[col_name].astype(object)
            logging.info(f'\n\n\n\nNumeric column {col_name}::: head: {self.data[col_name].head().tolist()}')
            logging.info(f'\n\n\n\nNumeric column {col_name}::: tail: {self.data[col_name].tail().tolist()}')

    def __preprocess_text_columns(self, bulk_preprocessing):
        t1 = time()
        if bulk_preprocessing:
            text_cols = set(self.data.select_dtypes(include=['object']).columns) - set(self.atomic_files.list_columns_with_categories)
            for col_name in text_cols:
                logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Preprocessing text column {col_name}')

                text_to_category_map1 = self.text_categorizer.prepare_categories(self.data[col_name], column_name_prefix=f'{col_name}_A', threshold=NMM_CONFIG.CAT_A_THRESH)
                category_A = self.data[col_name].apply(lambda x: text_to_category_map1[x] if x in text_to_category_map1 else None)
                if Entities_Preprocessor.is_categorization_needed(category_A):
                    logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Categorizing text column {col_name} into l1 category.')
                    self.data[f'{col_name}_category_A'] = category_A
                    if col_name not in self.atomic_files.entities_categories_maps:
                        self.atomic_files.entities_categories_maps[col_name] = {}
                    self.atomic_files.entities_categories_maps[col_name]['cat_A'] = text_to_category_map1
                    logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Created {col_name}_to_category_map1::: {text_to_category_map1}')

                text_to_category_map2 = self.text_categorizer.prepare_categories(self.data[col_name], column_name_prefix=f'{col_name}_B', threshold=NMM_CONFIG.CAT_B_THRESH)
                category_B = self.data[col_name].apply(lambda x: text_to_category_map2[x] if x in text_to_category_map2 else None)
                if Entities_Preprocessor.is_categorization_needed(category_B):
                    logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Categorizing text column {col_name} into l2 category.')
                    self.data[f'{col_name}_category_B'] = category_B
                    if col_name not in self.atomic_files.entities_categories_maps:
                        self.atomic_files.entities_categories_maps[col_name] = {}
                    self.atomic_files.entities_categories_maps[col_name]['cat_B'] = text_to_category_map2
                    logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Created {col_name}_to_category_map2: {text_to_category_map2}')
        else:
            text_cols = set(self.data.select_dtypes(include=['object']).columns) - set(self.atomic_files.list_columns_with_categories)
            for col_name in text_cols:
                logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Preprocessing text column {col_name}')
                category_maps = self.atomic_files.entities_categories_maps.get(col_name)
                text_to_category_map1 = category_maps['cat_A'] if category_maps is not None and 'cat_A' in category_maps else {}
                text_to_category_map2 = category_maps['cat_B'] if category_maps is not None and 'cat_B' in category_maps else {}
                logging.info(f'\n\nNMM Entities Preprocessor::::::: {col_name}_to_category_map1::: {text_to_category_map1}')
                logging.info(f'\n\nNMM Entities Preprocessor::::::: {col_name}_to_category_map2::: {text_to_category_map2}')

                if text_to_category_map1:
                    # self.data[f'{col_name}_category_A'] = self.data[col_name].apply(lambda x: self.text_categorizer.define_a_category(x, text_to_category_map1))
                    self.data[f'{col_name}_category_A'] = self.text_categorizer.define_a_category(self.data[col_name], text_to_category_map1)
                if text_to_category_map2:
                    # self.data[f'{col_name}_category_B'] = self.data[col_name].apply(lambda x: self.text_categorizer.define_a_category(x, text_to_category_map2))
                    self.data[f'{col_name}_category_B'] = self.text_categorizer.define_a_category(self.data[col_name], text_to_category_map2)
        t2 = time()
        logging.info(f'\n\n\n\n\nNMM Preprocessor:::::::::::::::: Time taken for preprocessing text columns: {t2 - t1:0.2f} s')

    def __preprocess_list_columns(self, bulk_preprocessing):
        t1 = time()
        if bulk_preprocessing:
            for col_name in set(self.data.columns) & set(self.atomic_files.list_columns):
                logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Preprocessing list column {col_name}')
                exploded_df = self.data[[col_name]].explode(col_name)

                text_to_category_map1 = self.text_categorizer.prepare_categories(exploded_df[col_name], column_name_prefix=f'{col_name}_A', threshold=NMM_CONFIG.CAT_A_THRESH)
                exploded_df['category_A'] = exploded_df[col_name].apply(lambda x: text_to_category_map1[x] if x in text_to_category_map1 else None)
                if Entities_Preprocessor.is_categorization_needed(exploded_df['category_A']):
                    logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Categorizing list column {col_name} into l1 category.')
                    self.data[f'{col_name}_category_A'] = exploded_df.groupby(exploded_df.index)['category_A'].agg(list)
                    if col_name not in self.atomic_files.entities_categories_maps:
                        self.atomic_files.entities_categories_maps[col_name] = {}
                    self.atomic_files.entities_categories_maps[col_name]['cat_A'] = text_to_category_map1
                    logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Created {col_name}_to_category_map1::: {text_to_category_map1}')

                text_to_category_map2 = self.text_categorizer.prepare_categories(exploded_df[col_name], column_name_prefix=f'{col_name}_B', threshold=NMM_CONFIG.CAT_B_THRESH)
                exploded_df['category_B'] = exploded_df[col_name].apply(lambda x: text_to_category_map2[x] if x in text_to_category_map2 else None)
                if Entities_Preprocessor.is_categorization_needed(exploded_df['category_B']):
                    logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Categorizing list column {col_name} into l2 category.')
                    self.data[f'{col_name}_category_B'] = exploded_df.groupby(exploded_df.index)['category_B'].agg(list)
                    if col_name not in self.atomic_files.entities_categories_maps:
                        self.atomic_files.entities_categories_maps[col_name] = {}
                    self.atomic_files.entities_categories_maps[col_name]['cat_B'] = text_to_category_map2
                    logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Created {col_name}_to_category_map2: {text_to_category_map2}')
        else:
            for col_name in set(self.data.columns) & set(self.atomic_files.list_columns):
                logging.info(f'\n\nNMM Entities Preprocessor:::::::::::::: Preprocessing list column {col_name}')
                category_maps = self.atomic_files.entities_categories_maps.get(col_name)
                text_to_category_map1 = category_maps['cat_A'] if category_maps is not None and 'cat_A' in category_maps else {}
                text_to_category_map2 = category_maps['cat_B'] if category_maps is not None and 'cat_B' in category_maps else {}
                logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::{col_name}_to_category_map1::: {text_to_category_map1}')
                logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::{col_name}_to_category_map2::: {text_to_category_map2}')

                exploded_column = self.data[col_name].explode().astype(str)
                if text_to_category_map1:
                    # self.data[f'{col_name}_category_A'] = self.data[col_name].apply(lambda l: [self.text_categorizer.define_a_category(x, text_to_category_map1) for x in l])
                    mapped_values = self.text_categorizer.define_a_category(exploded_column, text_to_category_map1)
                    self.data[f'{col_name}_category_A'] = mapped_values.groupby(level=0).apply(list)

                if text_to_category_map2:
                    # self.data[f'{col_name}_category_B'] = self.data[col_name].apply(lambda l: [self.text_categorizer.define_a_category(x, text_to_category_map2) for x in l])
                    mapped_values = self.text_categorizer.define_a_category(exploded_column, text_to_category_map2)
                    self.data[f'{col_name}_category_B'] = mapped_values.groupby(level=0).apply(list)

        t2 = time()
        logging.info(f'\n\n\n\n\nNMM Preprocessor:::::::::::::::: Time taken for preprocessing list columns: {t2 - t1:0.2f} s')


    def batch_update_categories(self, atomic_files):
        self.atomic_files = atomic_files

        logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::: data size: {self.atomic_files.user_profiles.shape[0]}')
        logging.info(f'\n\n\n\nNMM Entities Preprocessor:::: no_of_batches: {self.atomic_files.no_of_batches}')

        if self.atomic_files.user_profiles.shape[0] >= self.feature_config.BULK_PREPROCESS_THRESHOLD * self.atomic_files.no_of_batches:
            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Resetting category column for complete data. ')
            self.data = self.atomic_files.user_profiles.copy()

            # removing unwanted columns. Only profile columns are needed.
            category_columns = [col for col in self.data.columns if '_category_A' in col or '_category_B' in col]
            columns_not_needed = set(category_columns) | set(self.atomic_files.user_profiles_default_columns)
            self.data = self.data[set(self.data.columns) - columns_not_needed]
            entity_table = self.atomic_files.entity_table

            # mapping of column hash values to actual values.
            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: columns to be processed: {self.data.columns} ')
            for col_name in self.data.columns:
                if '_category_A' not in col_name and '_category_B' not in col_name:
                    logging.info(f'\n\nNMM Entities Preprocessor:::::: column name {col_name} ')
                    if col_name in self.atomic_files.list_columns:
                        self.data[col_name] = self.data[col_name].apply(lambda l: [entity_table.get(x, x) for x in l] if isinstance(l, list) else [entity_table.get(l, l)])
                    else:
                        self.data[col_name] = self.data[col_name].map(entity_table)
                        # replacing numeric bin column to mean numeric value.
                        if col_name in self.atomic_files.entities_numeric_bins:
                            self.data[col_name] = self.data[col_name].apply(lambda value: self.convert_bin_to_mean_value(value))

            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: complete data head: {self.data.head().to_dict()} ')
            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: complete data tail: {self.data.tail().to_dict()} ')

            self.__process_column_types()
            self.__filter_columns()
            self.__preprocess_text_columns(bulk_preprocessing=True)
            self.__preprocess_list_columns(bulk_preprocessing=True)
            self.__preprocess_numeric_columns(bulk_preprocessing=True)

            # changing the user profiles with actual values along with category column.
            for col_name in self.data.columns:
                self.atomic_files.user_profiles[col_name] = self.data[col_name]
            # drop columns from user profiles if dropped by entity preprocessor.
            self.atomic_files.dropped_columns = [one for one in self.atomic_files.dropped_columns if one in self.atomic_files.user_profiles.columns]
            self.atomic_files.user_profiles.drop(columns=self.atomic_files.dropped_columns, inplace=True)

            self.atomic_files.no_of_batches = self.data.shape[0] // self.feature_config.BULK_PREPROCESS_THRESHOLD + 1
            logging.info(f'\n\n\n\nNMM Entities Preprocessor:::::: Category column resetting completed. ')
            return self.atomic_files, True
        return self.atomic_files, False


    def preprocess(self, data: pd.DataFrame, bulk_preprocessing=False):
        self.__load_atomic_files()

        # if any attribute is not present in the loaded object from old version.
        self.atomic_files.initialize_defaults()

        id_column = data[CONST.UPROF_COLS.ID]
        data.drop(columns=[CONST.UPROF_COLS.ID], inplace=True)
        # data.fillna('unknown', inplace=True)
        self.data = data
        self.__process_column_types()
        logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::::::::list columns detected: {self.atomic_files.list_columns}')
        self.__filter_columns()
        self.__preprocess_text_columns(bulk_preprocessing)
        self.__preprocess_list_columns(bulk_preprocessing)
        # logging.info(f"\n\n\nColumn Category check : \n\nCol values{self.data['SKILLS_TECHNICAL'].tolist()}\n\nCat values: {self.data['SKILLS_TECHNICAL_category_A'].tolist()}\n\n")
        # raise Exception("stop here")
        self.__preprocess_numeric_columns(bulk_preprocessing)

        self.data[CONST.UPROF_COLS.ID] = id_column
        # logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::::::::\ndata after entity processed :: head: {self.data.head().to_dict()}')
        # logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::::::::\ndata after entity processed :: tail: {self.data.tail().to_dict()}')
        logging.info(f'\n\n\n\nNMM Entities Preprocessor::::::::::::::\ndata after entity processed :: shape: {self.data.shape}')

        logging.info(f'\n\nNMM Entities Preprocessor::::::::::::::\ncolumn names: {self.data.columns.tolist()}')
        if bulk_preprocessing:
            self.atomic_files.no_of_batches = self.atomic_files.user_profiles.shape[0] // self.feature_config.BULK_PREPROCESS_THRESHOLD + 1
        return self.data, self.atomic_files

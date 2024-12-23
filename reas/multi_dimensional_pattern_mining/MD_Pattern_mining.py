import pandas as pd
import numpy as np
import time
import multiprocessing as mp

from src.PurchaseAnalytics.reas.multi_dimensional_pattern_mining.BUC import My_BUC
from src.PurchaseAnalytics.reas.multi_dimensional_pattern_mining.PrefixSpan import PrefixSpan
import logging
# from resources.handlers.tools import timeout

class MultiDimensionalSequenceMiner:

    def __init__(self, user_df, sequence_df, minimum_support, user_id, product_id):
        logging.info(f'MDSPM:: init() called, Minimum support count : {minimum_support}')
        if minimum_support is None or minimum_support < 2:
            raise ValueError(f'Minimum support count must be greater than or equal to 1 Given Minimum Support Count is {minimum_support}')
        self.minimum_support = minimum_support
        self.user_id = user_id
        self.product_id = product_id
        self.md_results = []

        temp_user_df_columns = user_df.select_dtypes(exclude=["number", "bool_"]).columns.values.tolist()
        if self.user_id not in temp_user_df_columns:
            temp_user_df_columns.append(self.user_id)
        logging.info(f'MDSPM:: Actual User df columns: {user_df.columns} After removing Numeric and Boolean type of '
                     f'columns: {temp_user_df_columns}')

        self.user_df = user_df[temp_user_df_columns]
        self.sequence_df = sequence_df
        self.inverted_index = {}

    def check_duplicates(self, df):
        value_count = df.nunique(dropna=False).to_dict()
        columns = sorted(value_count, key=value_count.get)
        from collections import defaultdict
        duplicate_columns = defaultdict(list)
        for i in range(len(columns)):
            duplicate_columns[columns[i]] = []
            for j in range(i + 1, len(columns)):
                if df[columns[i]].nunique() == df[columns[j]].nunique():
                    temp = df.groupby(columns[i])[columns[j]].nunique(dropna=False)
                    is_duplicate = temp.eq(1).all()
                    if is_duplicate:
                        duplicate_columns[columns[i]].append(columns[j])
        logging.info(f'MDSPM:: Duplicate columns in User Df: {duplicate_columns}')
        removable_columns = set(sum(list(duplicate_columns.values()), []))
        return removable_columns

    def modify_user_df(self, thres=0.6):
        df = self.user_df
        threshold = int(len(df) * thres)
        is_na_count = df.isna().sum()
        all_null_columns = is_na_count[is_na_count == len(df)].index.tolist()
        logging.info(f'MDSPM:: all rows None contains columns: {all_null_columns}')
        threshold_meet_columns = df.nunique(dropna=False)[df.nunique(dropna=False) <= threshold].index.tolist()
        threshold_meet_columns = [i for i in threshold_meet_columns if i not in all_null_columns]
        logging.info(f'MDSPM:: Columns that have 60% or less than 60% unique values: {threshold_meet_columns}')
        removable_columns = self.check_duplicates(self.user_df[threshold_meet_columns])
        considerable_columns = [i for i in threshold_meet_columns if i not in removable_columns]

        if self.user_id not in considerable_columns:
            considerable_columns.append(self.user_id)
        logging.info(f'MDSPM:: considerable columns: {considerable_columns}')
        logging.info(f'MDSPM:: removable columns because of duplicate in User Df: {removable_columns}')
        self.user_df = self.user_df[considerable_columns]

    def mine_MD_patterns(self, is_multiprocess=False):
        self.fill_inverted_index()
        self.modify_user_df()
        logging.info('MDSPM:: fill_inverted_index completed')
        logging.info(f'MDSPM:: User features df: {self.user_df.shape}')

        sequence_data = self.sequence_df[self.product_id].tolist()
        t1 = time.time()
        logging.info(f'MDSPM:: Prefix Span algorithm Started')
        ps = PrefixSpan(sequence_data, self.minimum_support)
        prefix_span_results = ps.find_sequence_patterns()
        t2 = time.time()
        logging.info(f"MDSPM::Prefix span patterns count {len(prefix_span_results)} time :: {t2 - t1}")
        mp_input = []
        logging.info(f'MDSPM:: is multiprocess: {is_multiprocess}')
        if is_multiprocess:
            for _, row in prefix_span_results.iterrows():
                mp_input.append((_, row))
            self.md_results = [item for data in self._multiprocess_BUC(mp_input) for item in data]
        else:
            for _, row in prefix_span_results.iterrows():
                self._get_matching_features(_, row)

    def _get_matching_features(self, _, row):
        current_sequence = row['pattern']
        support = row['support']
        feature_df = self._extract_all_matching_features(current_sequence)
        column_names = feature_df.columns.tolist()
        BUC = My_BUC(feature_df, self.minimum_support)
        BUC.compute(column_names)
        feature_results = BUC.get_post_processed_results()
        return self._add_md_results(feature_results, current_sequence, support)

    def _extract_all_matching_features(self, current_sequence):
        user_ids = self.find_user_ids_with_inverted_index(current_sequence)
        user_ids = set(user_ids)
        extracted_feature_df = self.user_df[self.user_df[self.user_id].isin(user_ids)]
        new_df = extracted_feature_df.drop(columns=[self.user_id])
        return new_df

    def find_user_ids_with_inverted_index(self, input_sequence):
        result_users = None
        indices = None
        for product in input_sequence:
            if result_users is not None:
                current_users = self.inverted_index[product]['users']
                current_indices = self.inverted_index[product]['indices']

                for index, user_id in enumerate(result_users):
                    if user_id not in current_users:
                        del result_users[index]
                        del indices[index]
                    else:
                        current_user_indices = current_indices[current_users.index(user_id)]
                        result_user_indices = indices[index]
                        if not self.is_valid(current_user_indices, result_user_indices):
                            del result_users[index]
                            del indices[index]
                        else:
                            indices[index] = current_user_indices
            else:
                result_users = self.inverted_index[product]['users'].copy()
                indices = self.inverted_index[product]['indices'].copy()
        return result_users

    def is_valid(self, current_user_indices, result_user_indices):
        result_index = result_user_indices[0]
        i = 0

        while i < len(current_user_indices):
            if current_user_indices[i] > result_index:
                return True
            i += 1
        return False

    def _add_md_results(self, feature_results, current_sequence, support):
        # new_feature_result = []
        # for seq in sorted(feature_results, key=lambda x: len(x), reverse=True):
        #     if not any(all(item in result_seq for item in seq) for result_seq in new_feature_result):
        #
        #         new_feature_result.append(seq)
        # print('new_feature_result', new_feature_result==feature_results)
        # print(new_feature_result, current_sequence, support)

        for result in feature_results:
            self.md_results.append((result, current_sequence, support))
        return self.md_results

    def get_result_as_df(self):
        result_df = pd.DataFrame(self.md_results, columns=['feature', 'sequence', 'support'])
        logging.info(f'MDSPM:: MDS algorithm result df shape: {result_df.shape}')
        logging.info(f"MDSPM:: Result of MDS algorithm {result_df.to_dict('records')}")
        return result_df

    def _multiprocess_BUC(self, args):
        with mp.Pool() as pool:
            ans = pool.starmap(self._get_matching_features, args)
        return ans

    def fill_inverted_index(self):
        logging.info(f'MDSPM:: In fill_inverted_index transaction / sequence df shape: {self.sequence_df.shape}')
        for index, row in self.sequence_df.iterrows():
            sequence = row[self.product_id]
            user_id = row[self.user_id]
            for index, product in enumerate(sequence):
                if product not in self.inverted_index:
                    self.inverted_index[product] = {"users": [user_id], "indices": [[index]]}
                else:
                    user_list = self.inverted_index[product]['users']
                    indices = self.inverted_index[product]['indices']
                    if user_id not in user_list:
                        user_list.append(user_id)
                        indices.append([index])
                    else:
                        corresponding_user_index = user_list.index(user_id)
                        indices[corresponding_user_index].append(index)


############################## Testing ans configuration ########################

def get_last_n_items(sequence):
    if len(sequence) > 30:
        return sequence[-30:]
    return sequence


def sample_dataset():
    user_df = pd.read_csv('/Users/muthu-16104/Downloads/MDSPM_dataset/user_data.csv')
    user_unique_column = 'reas_user_id'
    transaction_df = pd.read_csv('/Users/muthu-16104/Downloads/MDSPM_dataset/transaction_data.csv')
    user_id_col_in_trans_df = 'reas_user_id'
    product_id_column = 'reas_product_id'
    user_df['new col'] = user_df['MAILINGCITY']
    df = transaction_df.groupby(user_id_col_in_trans_df)[product_id_column].agg(list).reset_index()

    user_dataset = user_df.rename(columns={user_unique_column: user_id_col_in_trans_df})
    minimum_support_count = 2
    mds_obj = MultiDimensionalSequenceMiner(user_dataset, df, minimum_support_count,
                                            user_id_col_in_trans_df, product_id_column)
    mds_obj.mine_MD_patterns()
    seq_pattern_df = mds_obj.get_result_as_df()
    seq_pattern_df = seq_pattern_df.sort_values(by='support', ascending=False, ignore_index=True)
    print(seq_pattern_df)
    # print(seq_pattern_df['sequence'])

    user_df = pd.DataFrame()
    for i in range(70):
        user_df[i] = [str(i + 1)]
    user_df['user_id'] = ['user1']

    transaction_df = pd.DataFrame()
    transaction_df['user_id'] = ['user1']
    transaction_df['sequence'] = [[1, 2]]

    try:
        # @timeout(1)
        def mdspm_algo():
            mds_obj = MultiDimensionalSequenceMiner(user_df, transaction_df, minimum_support_count,
                                                    'user_id', 'sequence')

            mds_obj.mine_MD_patterns(is_multiprocess=True)
            seq_pattern_df = mds_obj.get_result_as_df()
            print(seq_pattern_df)

        mdspm_algo()
    except Exception as e:
        print(e)


def sample_dataset1():
    df = pd.read_csv('/Users/muthu-16104/Downloads/sample_dataset_preprocessing/daily_needs_sample_dataset_new.csv')
    print(df.columns)
    user_col = ['customer_id', 'age', 'gender', 'employee_status']
    trans_col = ['product_id', 'customer_id']
    customer_id = 'customer_id'
    product_id = 'product_id'

    user_df = df[user_col].drop_duplicates(keep='first', ignore_index=True)
    user_df = user_df.groupby(customer_id).first().reset_index()
    user_df['all none'] = None
    transaction_df = df[trans_col]

    transaction_df = transaction_df.groupby(customer_id)[product_id].agg(list).reset_index()

    mds_obj = MultiDimensionalSequenceMiner(user_df, transaction_df, 2,
                                            customer_id, product_id)
    mds_obj.mine_MD_patterns(is_multiprocess=True)
    seq_pattern_df = mds_obj.get_result_as_df()
    print(seq_pattern_df)


if __name__ == '__main__':
    sample_dataset1()
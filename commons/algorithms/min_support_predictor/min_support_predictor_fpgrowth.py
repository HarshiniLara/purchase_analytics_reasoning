import time
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpcommon as fpc
from collections import defaultdict, Counter
import logging as log
import traceback
import warnings

warnings.simplefilter('ignore')

# log.getLogger().addHandler(log.StreamHandler())
# log.getLogger().setLevel(log.DEBUG)


class MinimumSupportPredictor:
    def __init__(self, itemsets, minsup_count=1):
        start_time = time.time()
        te = TransactionEncoder()
        te_trans = te.fit(itemsets).transform(itemsets)
        df = pd.DataFrame(te_trans, columns=te.columns_)

        self.trans_count = len(df)
        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Products Count - {len(df.columns)}'
        log.info(msg)

        trans_se = pd.Series(itemsets)
        trans_lens_se = trans_se.apply(len)
        min_trans_len = trans_lens_se.min()
        max_trans_len = trans_lens_se.max()
        avg_trans_len = round(trans_lens_se.mean(), 2)
        total_records_count = trans_lens_se.sum()

        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Total Records count - {total_records_count}'
        log.info(msg)
        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Minimum Transaction Length - {min_trans_len}'
        log.info(msg)
        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Maximum Transaction Length - {max_trans_len}'
        log.info(msg)
        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Average Transaction Length - {avg_trans_len}'
        log.info(msg)

        self.avg_trans_len = avg_trans_len

        minsup = 1 / self.trans_count



        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : Given transaction count - {self.trans_count}, assigned min sup count - {minsup_count} (minsup - {minsup})'
        log.info(msg)
        fptree = self.create_fptree(df=df, min_support=minsup)

        end_time = time.time()

        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.__init__() : FPTree creation completed, No of items in tree - {len(fptree.nodes)}, Time taken - {round(end_time-start_time, 6)} s'
        log.info(msg)

        self.fptree = fptree
        self.minsup_count = minsup_count

    def create_fptree(self, df, min_support=0.5, use_colnames=False, max_len=None, verbose=0):
        """Get frequent itemsets from a one-hot DataFrame

        Parameters
        -----------
        df : pandas DataFrame
          pandas DataFrame the encoded format. Also supports
          DataFrames with sparse data; for more info, please
          see https://pandas.pydata.org/pandas-docs/stable/user_guide/sparse.html#sparse-data-structures.

          Please note that the old pandas SparseDataFrame format
          is no longer supported in mlxtend >= 0.17.2.

          The allowed values are either 0/1 or True/False.
          For example,

        ```
               Apple  Bananas   Beer  Chicken   Milk   Rice
            0   True    False   True     True  False   True
            1   True    False   True    False  False   True
            2   True    False   True    False  False  False
            3   True     True  False    False  False  False
            4  False    False   True     True   True   True
            5  False    False   True    False   True   True
            6  False    False   True    False   True  False
            7   True     True  False    False  False  False
        ```

        min_support : float (default: 0.5)
          A float between 0 and 1 for minimum support of the itemsets returned.
          The support is computed as the fraction
          transactions_where_item(s)_occur / total_transactions.

        use_colnames : bool (default: False)
          If true, uses the DataFrames' column names in the returned DataFrame
          instead of column indices.

        max_len : int (default: None)
          Maximum length of the itemsets generated. If `None` (default) all
          possible itemsets lengths are evaluated.

        verbose : int (default: 0)
          Shows the stages of conditional tree generation.

        Returns
        -----------
        pandas DataFrame with columns ['support', 'itemsets'] of all itemsets
          that are >= `min_support` and < than `max_len`
          (if `max_len` is not None).
          Each itemset in the 'itemsets' column is of type `frozenset`,
          which is a Python built-in type that behaves similarly to
          sets except that it is immutable
          (For more info, see
          https://docs.python.org/3.6/library/stdtypes.html#frozenset).

        Examples
        ----------
        For usage examples, please see
        https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/

        """
        fpc.valid_input_check(df)

        if min_support <= 0.0:
            raise ValueError(
                "`min_support` must be a positive "
                "number within the interval `(0, 1]`. "
                "Got %s." % min_support
            )

        colname_map = None
        if use_colnames:
            colname_map = {idx: item for idx, item in enumerate(df.columns)}

        tree, _ = fpc.setup_fptree(df, min_support)

        return tree

    def generate_itemsets_msp(self, generator):
        all_sup_to_iset_counts = defaultdict(int)

        for sup_to_iset_counts in generator:
            for sup, iset_count in sup_to_iset_counts.items():
                all_sup_to_iset_counts[sup] += iset_count
        sup_iset_counts = pd.DataFrame(all_sup_to_iset_counts.items(), columns=['support', 'patterns_count'])

        return sup_iset_counts

    def fpg_step(self, tree, minsup, max_len=None):
        """
        Performs a recursive step of the fpgrowth algorithm.

        Parameters
        ----------
        tree : FPTree
        minsup : int

        Yields
        ------
        lists of strings
            Set of items that has occurred in minsup itemsets.
        """
        count = 0
        items = list(tree.nodes.keys())
        n_items = len(items)
        if tree.is_path():
            # If the tree is a path, we can combinatorally generate all
            # remaining itemsets without generating additional conditional trees

            item_counts = [tree.nodes[i][0].count for i in items]
            item_counts.sort(reverse=True)

            # Below code works well for any maxlen
            # size_remain = len(items)
            # if max_len:
            #     size_remain = max_len - len(tree.cond_items)
            #
            # sup_to_iset_count = defaultdict(int)
            # for i in range(size_remain):
            #
            #     iset_size = i + 1
            #
            #     supports = item_counts[i:]
            #     # iset_counts = [dp_table[j][iset_size] for j in range(iset_size, n_items+1)]
            #     iset_counts = [math.comb(j - 1, iset_size - 1) for j in range(iset_size, n_items + 1)]
            #     for sup, iset_count in zip(supports, iset_counts):
            #         sup_to_iset_count[sup] += iset_count

            # Below code works well for any maxlen
            # size_remain = len(items)
            # if max_len:
            #     size_remain = max_len - len(tree.cond_items)
            #
            # sup_to_iset_count = defaultdict(int)
            # for i in range(len(item_counts)):
            #     sup = item_counts[i]
            #     if i+1 < size_remain:
            #           iset_count = sum([math.comb(i, j) for j in range(i+1)])
            #     else:
            #           iset_count = sum([math.comb(i, j) for j in range(size_remain)])
            #     sup_to_iset_count[sup] += iset_count

            # Below code works well only for maxlen=None
            sup_to_iset_count = defaultdict(int)
            for i in range(len(item_counts)):
                sup = item_counts[i]
                iset_count = 2 ** i  # instead of sum([math.comb(i, j) for j in range(i+1)])
                sup_to_iset_count[sup] += iset_count

            # Below code works well for any maxlen
            # size_remain = n_items
            # sup_to_iset_count = defaultdict(int)
            # if max_len:
            #     size_remain = max_len - len(tree.cond_items)
            #     for i in range(size_remain, n_items):
            #         sup = item_counts[i]
            #         iset_count = sum([math.comb(i, j) for j in range(i + 1)])
            #         sup_to_iset_count[sup] += iset_count
            # for i in range(size_remain):
            #     sup = item_counts[i]
            #     iset_count = 2 ** i  # instead of sum([math.comb(i, j) for j in range(i+1)])
            #     sup_to_iset_count[sup] += iset_count

            yield sup_to_iset_count

        elif not max_len or max_len > len(tree.cond_items):
            # sup_to_iset_count = defaultdict(int)
            # for item in items:
            #     sup = sum([node.count for node in tree.nodes[item]])
            #     sup_to_iset_count[sup] += 1

            sup_to_iset_count = Counter()
            supports = [sum([node.count for node in tree.nodes[item]]) for item in items]
            sup_to_iset_count.update(supports)
            sup_to_iset_count = dict(sup_to_iset_count)

            yield sup_to_iset_count

        # Generate conditional trees to generate frequent itemsets one item larger
        if not tree.is_path() and (not max_len or max_len > len(tree.cond_items)):
            item_counts = {itm: tree.nodes[itm][0].count for itm in items}
            items.sort(key=item_counts.get, reverse=True)
            for item in items:
                cond_tree = tree.conditional_tree(item, minsup)

                cond_generator = self.fpg_step(cond_tree, minsup, max_len)  # , dp_table)
                for sup_to_iset_count in cond_generator:
                    yield sup_to_iset_count

    def count_fpgrowth(self, fptree, minsup_count, max_len=None):
        generator = self.fpg_step(fptree, minsup_count, max_len)
        sup_iset_counts = self.generate_itemsets_msp(generator)
        return sup_iset_counts

    def get_ms_by_patterns_count(self, patterns_count: int,  max_times=5):
        msg = f"minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : No of Patterns requested - {patterns_count}, and allowed max_times - {max_times}"
        log.info(msg)
        sup_trans_count_map = None
        req_support_count = 1
        try:
            threshold_avg_len = 15
            if self.avg_trans_len > threshold_avg_len:
                raise Exception(f'Avg transaction length ({self.avg_trans_len}) is greater than threshold value ({threshold_avg_len}).')
            try:
                fptree = self.fptree
                minsup_count = self.minsup_count

                start_time = time.time()
                sup_isets_count = self.count_fpgrowth(fptree=fptree,
                                                      minsup_count=minsup_count)
                end_time = time.time()

                msg = f"minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Time taken to generate 'minsupport to patterns count map' is - {round(end_time-start_time, 6)} s"
                log.info(msg)
                if len(sup_isets_count) > 0:
                    sup_isets_count.sort_values(by='support', inplace=True, ascending=False)

                    sup_isets_count['cumulative_patterns_count'] = sup_isets_count['patterns_count'].cumsum()

                    sup_trans_count_map = sup_isets_count[['support', 'cumulative_patterns_count']]
                    sup_trans_count_map['support'] = sup_trans_count_map['support'].div(self.trans_count)
                    sup_trans_count_map = {sup: int(patterns_count) for sup, patterns_count in sup_trans_count_map.values.tolist()}

                    sup_counts_for_below_patterns_count = sup_isets_count['support'][
                        sup_isets_count['cumulative_patterns_count'] <= patterns_count]
                    if len(sup_counts_for_below_patterns_count) > 0:
                        req_support_count = sup_counts_for_below_patterns_count.iloc[-1]
                    elif len(sup_isets_count) > 0:
                        req_support_count, cumulative_patterns_count = sup_isets_count[['support', 'cumulative_patterns_count']].iloc[0]
                        max_limit = max_times * patterns_count
                        if cumulative_patterns_count > max_limit:
                            req_support_count = self.trans_count
                            msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : cumulative_patterns_count ({cumulative_patterns_count}) exceeds max_limit ({max_limit})'
                            log.info(msg)
                            msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Setting minsup to 1'
                            log.info(msg)
                    else:
                        req_support_count = self.trans_count
                        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : No proper min_sup found'
                        log.info(msg)
                        msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Setting minsup to 1'
                        log.info(msg)
                else:
                    msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : No of records in sup_isets_count df is 0'
                    log.info(msg)
                    req_support_count = self.trans_count
                    msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Setting minsup to 1'
                    log.info(msg)

                msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : min_support to patterns count map - {sup_trans_count_map}'
                log.info(msg)
                msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Predicted minsup count - {req_support_count}'
                log.info(msg)
            except Exception:
                msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Exception occurred - {traceback.format_exc()}'
                log.error(msg)

                req_support_count = self.trans_count
                msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Setting minsup to 1 (inner except block)'
                log.info(msg)

            req_support = req_support_count / self.trans_count

            msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Predicted minimum support - {req_support}'
            log.info(msg)
        except Exception:
            msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Exception occurred - {traceback.format_exc()}'
            log.error(msg)
            msg = f'minimum_support_predictor.py : MinimumSupportPredictor.get_ms_by_patterns_count() : Setting minsup to 1 (outer except block)'
            log.info(msg)
            req_support = 1
            sup_trans_count_map = dict()

        return req_support, sup_trans_count_map


# def main():
#     ds_location = r'/Users/elavarasa-11656/Desktop/works/cpq/'
#     ds_file_name = "quotes_and_lineitems_300.csv"
#     ds_file = ds_location + ds_file_name
#     ds = pd.read_csv(ds_file)
#     trans_df = ds.groupby(['quote_id'])['product_id'].apply(frozenset).reset_index(name='itemset')['itemset']
#
#     trans_df_a = pd.Series([['a', 'c', 'd', 'f'],
#                             ['a', 'c', 'd', 'g'],
#                             ['a', 'c', 'd'],
#                             ['a', 'c', 'e'],
#                             ['a', 'c', 'e'],
#                             ['a', 'c'],
#                             ['a'],
#                             ['a', 'b'],
#                             ['a', 'b'],
#                             ['h', 'd', 'g'],
#                             ['h', 'd', 'f'],
#                             ['h']])
#
#     trans_df_b = pd.Series([['a', 'c', 'd', 'f'],
#                             ['g', 'h', 'i'],
#                             ['j', 'k', 'l'],
#                             ['m', 'n', 'o'],
#                             ['p', 'q', 'r'],
#                             ['s', 't', 'u'],
#                             ['w', 'x', 'y'],
#                             ['z']])
#
#     trans_df = trans_df_b
#
#     obj = MinimumSupportPredictor(itemsets=trans_df,minsup_count=1)
#     sup, sup_trans_count_map = obj.get_ms_by_patterns_count(patterns_count=2)
#
#     print(f'Required Minimum Support - {sup}')
#     print(f'Support to Trans Count Map - {sup_trans_count_map}')
#
# def main2():
#     ds_location = r'/Users/elavarasa-11656/Desktop/works/cpq/other datasets/product_rules_datasets/'
#     # ds_file_name = "uk_ecommerce_online_retail_less_than_15_product_transactions.csv"
#     # ds_file_name = "uk_ecommerce_transaction_less_than25.csv"
#     ds_file_name = "uk_ecommerce_online_retail.csv"
#     ds_file = ds_location + ds_file_name
#     ds = pd.read_csv(ds_file)
#     trans_df = ds.groupby(['TransactionNo'])['ProductNo'].apply(frozenset).reset_index(name='itemset')['itemset']
#
#     min_trans_len = 1
#     max_trans_len = 2000
#     trans_df = trans_df.to_frame()
#     trans_df['trans_len'] = trans_df['itemset'].apply(len)
#     trans_df = trans_df['itemset'][trans_df['trans_len'].apply(lambda trans_len: min_trans_len <= trans_len <= max_trans_len)]
#
#     # products_count = 13693
#     # transactions_count = 310
#     # req_avg_trans_len = 150
#     # trans_df = generate_random_dataset(trans_count=transactions_count,
#     #                                    products_count=products_count,
#     #                                    req_avg_length=req_avg_trans_len)
#
#
#     trans_df = trans_df
#
#     strat_time = time.time()
#     # print(f'STARTED TIME - {datetime.now()}')
#     obj = MinimumSupportPredictor(itemsets=trans_df,minsup_count=1)
#     cur_time = time.time()
#     # print(f'Time taken for FPTree creation- {cur_time - strat_time} s')
#     sup, sup_trans_count_map = obj.get_ms_by_patterns_count(patterns_count=3000)
#     end_time = time.time()
#     # print(f'Time taken for MSP - {end_time - cur_time} s')
#     # print(f'Total time taken - {end_time-strat_time} s')
#
#
#     print(f'Required Minimum Support - {sup}')
#     print(f'Support to Trans Count Map - {sup_trans_count_map}')
#
# # def generate_random_dataset(trans_count, products_count, req_avg_length):
# #     itemsets = []
# #     for i in range(trans_count):
# #         itemset = [random.randrange(0, products_count)for j in range(req_avg_length)]
# #         itemsets.append(itemset)
# #     return pd.Series(itemsets)
#
#
# if __name__ == '__main__':
#     main2()

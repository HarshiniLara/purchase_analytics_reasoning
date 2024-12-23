from mlxtend.preprocessing import TransactionEncoder
import pandas as pd
import numpy as np
import heapq
import warnings
from collections import defaultdict
from itertools import combinations
from mlxtend.frequent_patterns.fpgrowth import fpgrowth as actual_fpg
import logging as log
import time
from itertools import chain

# log.getLogger().addHandler(log.StreamHandler())
# log.getLogger().setLevel(log.DEBUG)


def calculate_time(func):
    def inner(*args, **kwargs):
        begin = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        time_taken = round(end - begin, 9)
        log.info(f"Total time taken by {func.__name__} function : {time_taken} seconds")
        return result

    return inner


class DynamicMinsupFPGrowth:
    def __init__(self):
        self.arrived_minsup_count = 1

    class FPTree(object):
        def __init__(self, rank=None, dynamicMinsupFPG=None):
            self.dynamicMinsupFPG = dynamicMinsupFPG
            self.root = dynamicMinsupFPG.FPNode(None, dynamicMinsupFPG=self.dynamicMinsupFPG)
            self.nodes = defaultdict(list)
            self.cond_items = []
            self.rank = rank
            self.all_item_counts = dict()

        def conditional_tree(self, cond_item, minsup, all_item_counts):
            """
            Creates and returns the subtree of self conditioned on cond_item.

            Parameters
            ----------
            cond_item : int | str
                Item that the tree (self) will be conditioned on.
            minsup : int
                Minimum support threshold.

            Returns
            -------
            cond_tree : FPtree
            """
            # Find all path from root node to nodes for item
            branches = []
            count = defaultdict(int)
            for node in self.nodes[cond_item]:
                branch = node.itempath_from_root()
                branches.append(branch)
                for item in branch:
                    count[item] += node.count

            # Define new ordering or deep trees may have combinatorially explosion
            items = [item for item in count if count[item] >= minsup]
            items.sort(key=count.get)
            rank = {item: i for i, item in enumerate(items)}

            # Create conditional tree
            cond_tree = self.dynamicMinsupFPG.FPTree(rank, dynamicMinsupFPG=self.dynamicMinsupFPG)
            cond_tree.all_item_counts = count
            for idx, branch in enumerate(branches):
                branch = sorted(
                    [i for i in branch if i in rank], key=rank.get, reverse=True
                )
                cond_tree.insert_itemset(branch, self.nodes[cond_item][idx].count)
            cond_tree.cond_items = self.cond_items + [cond_item]

            return cond_tree

        def insert_itemset(self, itemset, count=1):
            """
            Inserts a list of items into the tree.

            Parameters
            ----------
            itemset : list
                Items that will be inserted into the tree.
            count : int
                The number of occurrences of the itemset.
            """
            self.root.count += count

            if len(itemset) == 0:
                return

            # Follow existing path in tree as long as possible
            index = 0
            node = self.root
            for item in itemset:
                if item in node.children:
                    child = node.children[item]
                    child.count += count
                    node = child
                    index += 1
                else:
                    break

            # Insert any remaining items
            for item in itemset[index:]:
                child_node = self.dynamicMinsupFPG.FPNode(item, count, node, dynamicMinsupFPG=self.dynamicMinsupFPG)
                self.nodes[item].append(child_node)
                node = child_node

        def is_path(self):
            if len(self.root.children) > 1:
                return False
            for i in self.nodes:
                if len(self.nodes[i]) > 1 or len(self.nodes[i][0].children) > 1:
                    return False
            return True

    class FPNode(object):
        def __init__(self, item, count=0, parent=None, dynamicMinsupFPG=None):
            self.item = item
            self.count = count
            self.parent = parent
            self.children = defaultdict(dynamicMinsupFPG.FPNode)

            if parent is not None:
                parent.children[item] = self

        def itempath_from_root(self):
            """Returns the top-down sequence of items from self to
            (but not including) the root node."""
            path = []
            if self.item is None:
                return path

            node = self.parent
            while node.item is not None:
                path.append(node.item)
                node = node.parent

            path.reverse()
            return path

    class PriorityQueue:
        def __init__(self, k):
            self.top_patterns = list()
            heapq.heapify(self.top_patterns)
            self.k = k
            self.min_support = 1

        def save_patterns(self, itemset, support):
            if not self.is_queue_full():
                heapq.heappush(self.top_patterns, (support, itemset))
                # if queue is not full keep minsupport as initially fixed min support (default 1)

            elif support > self.get_min_support():
                heapq.heappush(self.top_patterns, (support, itemset))
                while len(self.top_patterns) > self.k:
                    heapq.heappop(self.top_patterns)
                    heapq.heapify(self.top_patterns)

                self.min_support = self.top_patterns[0][0]

            return self.min_support

        def get_patterns_from_heap(self):
            patterns = pd.DataFrame(self.top_patterns, columns=['support', 'itemsets'])
            patterns = patterns.sort_values(by='support', ascending=False, ignore_index=True)
            return patterns

        def get_min_support(self):
            return self.min_support

        def is_queue_full(self):
            if len(self.top_patterns) >= self.k:
                return True
            else:
                return False

    def valid_input_check(self, df):
        if f"{type(df)}" == "<class 'pandas.core.frame.SparseDataFrame'>":
            msg = (
                "SparseDataFrame support has been deprecated in pandas 1.0,"
                " and is no longer supported in mlxtend. "
                " Please"
                " see the pandas migration guide at"
                " https://pandas.pydata.org/pandas-docs/"
                "stable/user_guide/sparse.html#sparse-data-structures"
                " for supporting sparse data in DataFrames."
            )
            raise TypeError(msg)

        if df.size == 0:
            return
        if hasattr(df, "sparse"):
            if not isinstance(df.columns[0], str) and df.columns[0] != 0:
                raise ValueError(
                    "Due to current limitations in Pandas, "
                    "if the sparse format has integer column names,"
                    "names, please make sure they either start "
                    "with `0` or cast them as string column names: "
                    "`df.columns = [str(i) for i in df.columns`]."
                )

        # Fast path: if all columns are boolean, there is nothing to checks
        all_bools = df.dtypes.apply(pd.api.types.is_bool_dtype).all()
        if not all_bools:
            warnings.warn(
                "DataFrames with non-bool types result in worse computational"
                "performance and their support might be discontinued in the future."
                "Please use a DataFrame with bool type",
                DeprecationWarning,
            )
            # Pandas is much slower than numpy, so use np.where on Numpy arrays
            if hasattr(df, "sparse"):
                if df.size == 0:
                    values = df.values
                else:
                    values = df.sparse.to_coo().tocoo().data
            else:
                values = df.values
            idxs = np.where((values != 1) & (values != 0))
            if len(idxs[0]) > 0:
                # idxs has 1 dimension with sparse data and 2 with dense data
                val = values[tuple(loc[0] for loc in idxs)]
                s = (
                        "The allowed values for a DataFrame"
                        " are True, False, 0, 1. Found value %s" % (val)
                )
                raise ValueError(s)

    def setup_fptree(self, df, min_support_count):
        num_itemsets = len(df.index)  # number of itemsets in the database

        is_sparse = False
        if hasattr(df, "sparse"):
            # DataFrame with SparseArray (pandas >= 0.24)
            if df.size == 0:
                itemsets = df.values
            else:
                itemsets = df.sparse.to_coo().tocsr()
                is_sparse = True
        else:
            # dense DataFrame
            itemsets = df.values

        # support of each individual item
        # if itemsets is sparse, np.sum returns an np.matrix of shape (1, N)
        item_support = np.array(np.sum(itemsets, axis=0)) #/ float(num_itemsets))
        sup = np.array(np.sum(itemsets, axis=0))

        item_support = item_support.reshape(-1)

        items = np.nonzero(item_support >= min_support_count)[0]
        all_items_count = {i: j for i, j in zip(items, sup)}

        # Define ordering on items for inserting into FPTree
        indices = item_support[items].argsort()
        rank = {item: i for i, item in enumerate(items[indices])}

        if is_sparse:
            # Ensure that there are no zeros in sparse DataFrame
            itemsets.eliminate_zeros()

        # Building tree by inserting itemsets in sorted order
        # Heuristic for reducing tree size is inserting in order
        #   of most frequent to least frequent
        tree = self.FPTree(rank, dynamicMinsupFPG=self)
        tree.all_item_counts = all_items_count
        for i in range(num_itemsets):
            if is_sparse:
                # itemsets has been converted to CSR format to speed-up the line
                # below.  It has 3 attributes:
                #  - itemsets.data contains non null values, shape(#nnz,)
                #  - itemsets.indices contains the column number of non null
                #    elements, shape(#nnz,)
                #  - itemsets.indptr[i] contains the offset in itemset.indices of
                #    the first non null element in row i, shape(1+#nrows,)
                nonnull = itemsets.indices[itemsets.indptr[i]: itemsets.indptr[i + 1]]
            else:
                nonnull = np.where(itemsets[i, :])[0]
            itemset = [item for item in nonnull if item in rank]
            itemset.sort(key=rank.get, reverse=True)
            tree.insert_itemset(itemset)

        return tree, rank

    def fpgrowth(self, df, minsup_count=1, use_colnames=False, min_len=None, max_len=None, k=1000):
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
        self.valid_input_check(df)

        colname_map = None
        if use_colnames:
            colname_map = {idx: item for idx, item in enumerate(df.columns)}

        tree, _ = self.setup_fptree(df, min_support_count=minsup_count)


        priority_queue = self.PriorityQueue(k)
        self.fpg_step_without_size_remain(tree, minsup_count, colname_map, min_len, max_len, priority_queue)
        patterns = priority_queue.get_patterns_from_heap()
        if use_colnames:
            patterns['itemsets'] = patterns['itemsets'].apply(
                lambda iset: frozenset(colname_map[item] for item in iset))
        min_support_count = priority_queue.get_min_support()
        return patterns, min_support_count

    def fpg_step_without_size_remain(self, tree, minsup, colnames, min_len, max_len, priority_queue):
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
        items = tree.nodes.keys()

        items = list(sorted(items, key=tree.all_item_counts.get, reverse=True))

        if tree.is_path():
            # If the tree is a path, we can combinatorally generate all
            # remaining itemsets without generating additional conditional trees
            for i in range(len(items)):
                item = items[i]
                support = tree.all_item_counts.get(item)
                if support >= minsup or not priority_queue.is_queue_full():  # len(top_patterns_obj.top_patterns) < top_patterns_obj.k:
                    previous_items = items[:i]
                    upto_cur_item = items[:i + 1]
                    for r in range(1, len(upto_cur_item) + 1):
                        previous_items_combinations = list(combinations(previous_items, r))
                        if len(previous_items_combinations) == 0:
                            if support >= minsup or not priority_queue.is_queue_full():
                                iset = [item] + tree.cond_items
                                iset = frozenset(iset)

                                if len(iset) >= min_len and len(iset) <= max_len:
                                    minsup = priority_queue.save_patterns(iset, support)
                            else:
                                return
                        else:
                            for itemset in previous_items_combinations:
                                if support >= minsup or not priority_queue.is_queue_full():
                                    iset = list(itemset) + [item] + tree.cond_items
                                    iset = frozenset(iset)
                                    if len(iset) >= min_len and len(iset) <= max_len:
                                        minsup = priority_queue.save_patterns(iset, support)

                                else:
                                    return
                else:
                    break

        elif not max_len or max_len > len(tree.cond_items):
            for item in items:
                support = tree.all_item_counts.get(item)
                if support >= minsup or not priority_queue.is_queue_full():
                    iset = tree.cond_items + [item]
                    iset = frozenset(iset)

                    if len(iset) >= min_len and len(iset) <= max_len:
                        minsup = priority_queue.save_patterns(iset, support)
                else:
                    break

            for item in items:
                support = tree.all_item_counts.get(item)

                min_support = priority_queue.get_min_support()
                if not priority_queue.is_queue_full() or support > min_support:
                    cond_tree = tree.conditional_tree(item, minsup, tree.all_item_counts)
                    self.fpg_step_without_size_remain(cond_tree, minsup, colnames, min_len, max_len, priority_queue)
                else:
                    break

    def fpg_step(self, tree, minsup, colnames, min_len, max_len, top_patterns_obj):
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
        items = tree.nodes.keys()

        items = list(sorted(items, key=tree.all_item_counts.get, reverse=True))

        if tree.is_path():
            # If the tree is a path, we can combinatorally generate all
            # remaining itemsets without generating additional conditional trees
            size_remain = len(items) + 1
            if max_len:
                size_remain = max_len - len(tree.cond_items) + 1


            for i in range(len(items)):
                item = items[i]
                support = tree.all_item_counts.get(item)
                if support >= minsup or not top_patterns_obj.is_queue_full():
                    previous_items = items[:i]
                    upto_cur_item = items[:i + 1]
                    for r in range(1, min(size_remain, len(upto_cur_item) + 1)):
                        previous_items_combinations = list(combinations(previous_items, r))
                        if len(previous_items_combinations) == 0:
                            if support >= minsup or not top_patterns_obj.is_queue_full():
                                iset = [item] + tree.cond_items
                                iset = frozenset(iset)


                                if len(iset) >= min_len:  # and len(iset) <= max_len:
                                    minsup = top_patterns_obj.save_patterns(iset, support)
                            else:
                                return
                        else:
                            for itemset in previous_items_combinations:
                                if support >= minsup or not top_patterns_obj.is_queue_full():
                                    iset = list(itemset) + [item] + tree.cond_items
                                    iset = frozenset(iset)

                                    if len(iset) >= min_len:  # and len(iset) <= max_len:
                                        minsup = top_patterns_obj.save_patterns(iset, support)


                                else:
                                    return
                else:
                    break

        elif not max_len or max_len > len(tree.cond_items):
            for item in items:
                support = tree.all_item_counts.get(item)
                if support >= minsup or not top_patterns_obj.is_queue_full():
                    iset = tree.cond_items + [item]
                    iset = frozenset(iset)

                    if len(iset) >= min_len:  # and len(iset) <= max_len:
                        minsup = top_patterns_obj.save_patterns(iset, support)
                else:
                    break

            for item in items:
                support = tree.all_item_counts.get(item)

                min_support = top_patterns_obj.get_min_support()
                if not top_patterns_obj.is_queue_full() or support > min_support:
                    cond_tree = tree.conditional_tree(item, minsup, tree.all_item_counts)
                    self.fpg_step(cond_tree, minsup, colnames, min_len, max_len, top_patterns_obj)
                else:
                    break

    def inputs_validator(self,
                         itemsets,
                         minsup_count,
                         k,
                         min_pattern_len,
                         max_pattern_len):
        is_valid_inputs = True
        msg = f'Given minsup_count : {minsup_count}'
        log.info(msg)
        msg = f'Given k : {k}'
        log.info(msg)
        msg = f'Given min_pattern_len : {min_pattern_len}'
        log.info(msg)
        msg = f'Given max_pattern_len : {max_pattern_len}'
        log.info(msg)

        try:

            itemsets_type = type(itemsets)
            msg = f'itemsets type - {itemsets_type}'
            log.info(msg)

            itemsets_length = len(itemsets)
            msg = f'itemset count - {itemsets_length}'
            log.info(msg)

            assert itemsets_length > 0, f"itemsets length should be greater than 0 - {itemsets_length}"



            minsup_count_type = type(minsup_count)
            msg = f'minsup_count type - {minsup_count_type}'
            log.info(msg)

            assert minsup_count_type is int, f"minsup_count should be in 'int' type - ({minsup_count_type})"

            assert minsup_count > 0, f"minsup_count should be greater than 0"

            k_type = type(k)
            msg = f'k type - {k_type}'
            log.info(msg)

            assert k_type is int, f"k should be in 'int' type - ({k_type})"

            assert k > 0, f"k should be greater than 0"

            min_pattern_len_type = type(min_pattern_len)
            msg = f'min_pattern_len type - {min_pattern_len_type}'
            log.info(msg)

            assert min_pattern_len_type is int, f"min_pattern_len should be in 'int' type - ({min_pattern_len_type})"

            assert min_pattern_len > 0, f"min_pattern_len should be greater than 0"

            if max_pattern_len is not None:
                max_pattern_len_type = type(max_pattern_len)
                msg = f'max_pattern_len type - {max_pattern_len_type}'
                log.info(msg)

                assert max_pattern_len_type is int, f"max_pattern_len should be in 'int' type - ({max_pattern_len_type})"

                assert max_pattern_len > 0, f"min_pattern_len should be greater than 0"
        except AssertionError as e:
            msg = f'Unexpected input value occurred - {e}'
            log.info(msg)
            is_valid_inputs = False

        return is_valid_inputs

    @calculate_time
    def mine_patterns(self,
                      itemsets,
                      minsup_count=1,
                      k=100,
                      min_pattern_len=1,
                      max_pattern_len=None):
        patterns_df = pd.DataFrame(columns=['itemsets', 'support'])

        try:

            is_valid_inputs = self.inputs_validator(itemsets=itemsets,
                                                    minsup_count=minsup_count,
                                                    k=k,
                                                    min_pattern_len=min_pattern_len,
                                                    max_pattern_len=max_pattern_len)

            assert is_valid_inputs, f'Inputs validation failed.'

            trans_lens_se = itemsets.apply(len)
            min_trans_len = trans_lens_se.min()
            max_trans_len = trans_lens_se.max()
            avg_trans_len = round(trans_lens_se.mean(), 2)
            total_records_count = trans_lens_se.sum()
            items_count = len(set(chain.from_iterable(itemsets)))

            msg = f'Total Records count - {total_records_count}'
            log.info(msg)
            msg = f'Unique Items count - {items_count}'
            log.info(msg)
            msg = f'Minimum Transaction Length - {min_trans_len}'
            log.info(msg)
            msg = f'Maximum Transaction Length - {max_trans_len}'
            log.info(msg)
            msg = f'Average Transaction Length - {avg_trans_len}'
            log.info(msg)

            if max_pattern_len is None:
                max_pattern_len = max_trans_len

            assert min_pattern_len <= max_pattern_len, f'min_pattern_len({min_pattern_len}) should be less than or equal to max_pattern_len({max_pattern_len})'

            te = TransactionEncoder()
            te_ary = te.fit(itemsets).transform(itemsets)
            df = pd.DataFrame(te_ary, columns=te.columns_)
            patterns_df, arrived_minsup_count = self.fpgrowth(df,
                                                              minsup_count=minsup_count,
                                                              k=k,
                                                              min_len=min_pattern_len,
                                                              max_len=max_pattern_len,
                                                              use_colnames=True)
            self.arrived_minsup_count = arrived_minsup_count
            patterns_df.sort_values(by='support', ascending=False, ignore_index=True, inplace=True)

            msg = f'Arrived minimum support count - {arrived_minsup_count}'
            log.info(msg)

            msg = f"Covered items count - {len(set(chain.from_iterable(patterns_df['itemsets'])))}"
            log.info(msg)
        except AssertionError as e:
            msg = f'Assertion Failed - {e}'
            log.info(msg)

        except Exception as e:
            msg = f'Exception Occurred - {e}'
            log.info(msg)

        patterns_count = len(patterns_df)
        msg = f'Extracted patterns count - {patterns_count}'
        log.info(msg)

        return patterns_df

    # @calculate_time
    def mine_patterns_with_max_len(self,
                                   itemsets,
                                   minsup_count=1,
                                   k=100,
                                   max_pattern_len=None):
        patterns_df = self.mine_patterns(itemsets=itemsets,
                                         minsup_count=minsup_count,
                                         k=k,
                                         max_pattern_len=max_pattern_len)

        return patterns_df


@calculate_time
def actual_fpgrowth(trans_df,
                    min_sup_count,
                    min_len,
                    max_len):
    if min_len is None:
        min_len = 1
    msg = f'Minimum support count - {min_sup_count}'
    log.info(msg)
    trans_count = len(trans_df)
    minsup = min_sup_count / trans_count
    te = TransactionEncoder()
    te_ary = te.fit(trans_df).transform(trans_df)
    df = pd.DataFrame(te_ary, columns=te.columns_)

    if max_len == None:
        max_len = len(df.columns)

    patterns_df = actual_fpg(df=df,
                             min_support=minsup,
                             use_colnames=True,
                             max_len=max_len)
    patterns_df = patterns_df[patterns_df['itemsets'].apply(lambda iset: len(iset) >= min_len)]
    patterns_df = patterns_df[patterns_df['itemsets'].apply(lambda iset: len(iset) <= max_len)]
    patterns_df['support'] = patterns_df['support'].apply(lambda sup: round(sup * trans_count))
    patterns_df.sort_values(by='support', inplace=True, ascending=False, ignore_index=True)
    msg = f'Actual FPG extracted patterns count - {len(patterns_df)}'
    log.info(msg)

    return patterns_df


def convert_patterns_to_frozenset(patterns_df: pd.DataFrame):
    patterns_df = patterns_df[['itemsets', 'support']]
    converted_patterns_df = frozenset(patterns_df.to_records(index=False).tolist())
    return converted_patterns_df


def compare_fpgrowth_algorithms(trans_df,
                                min_sup_count,
                                min_len,
                                max_len,
                                k):
    if min_len is None:
        min_len = 1
    dfpg_obj = DynamicMinsupFPGrowth()

    dfpg_patterns_df = dfpg_obj.mine_patterns(itemsets=trans_df,
                                              minsup_count=min_sup_count,
                                              min_pattern_len=min_len,
                                              max_pattern_len=max_len,
                                              k=k)

    arrived_minsup_count = dfpg_obj.arrived_minsup_count
    actual_patterns_df = actual_fpgrowth(trans_df=trans_df,
                                         min_sup_count=arrived_minsup_count,
                                         max_len=max_len,
                                         min_len=min_len
                                         )
    actual_patterns_len = len(actual_patterns_df)

    dfpg_obj = DynamicMinsupFPGrowth()
    dfpg_patterns_df = dfpg_obj.mine_patterns(itemsets=trans_df,
                                              minsup_count=arrived_minsup_count,
                                              min_pattern_len=min_len,
                                              max_pattern_len=max_len,
                                              k=actual_patterns_len)

    converted_dfpg_patterns = convert_patterns_to_frozenset(patterns_df=dfpg_patterns_df)
    converted_actual_patterns = convert_patterns_to_frozenset(patterns_df=actual_patterns_df)
    if converted_actual_patterns == converted_dfpg_patterns:
        msg = 'EQUAL'
        log.info(msg)
    else:
        msg = f'common elements count - {len(converted_actual_patterns.intersection(converted_dfpg_patterns))}'
        log.info(msg)
        msg = f'difference patterns act to dfpg - {converted_actual_patterns.difference(converted_dfpg_patterns)}'
        log.info(msg)
        msg = f'difference patterns dfpg to act - {converted_dfpg_patterns.difference(converted_actual_patterns)}'
        log.info(msg)
        msg = 'NOT EQUAL'
        log.info(msg)


# def main():
#     ds_location = r'/Users/elavarasa-11656/Desktop/works/cpq/'
#     ds_file_name = "other datasets/product_rules_datasets/bread basket.csv"
#     ds_file = ds_location + ds_file_name
#     ds = pd.read_csv(ds_file)
#     print(f'Records count - {len(ds)}')
#     trans_df: pd.DataFrame = ds.groupby(['Transaction'])['Item'].apply(frozenset).reset_index(name='itemset')[
#         'itemset']
#
#     # trans_lens_se = trans_df.apply(len)
#     # min_trans_len = trans_lens_se.min()
#     # max_trans_len = trans_lens_se.max()
#     # avg_trans_len = round(trans_lens_se.mean(), 2)
#     # total_records_count = trans_lens_se.sum()
#     #
#     # msg = f'Total Records count - {total_records_count}'
#     # log.info(msg)
#     # msg = f'Transactions count - {len(trans_df)}'
#     # log.info(msg)
#     # msg = f'Minimum Transaction Length - {min_trans_len}'
#     # log.info(msg)
#     # msg = f'Maximum Transaction Length - {max_trans_len}'
#     # log.info(msg)
#     # msg = f'Average Transaction Length - {avg_trans_len}'
#     # log.info(msg)
#
#     trans_df = trans_df
#     min_sup_count = 1
#     min_len = 4
#     max_len = 4
#     k = 100
#
#     dfpg_obj = DynamicMinsupFPGrowth()
#     # dfpg_patterns_df = dfpg_obj.mine_patterns(itemsets=trans_df,
#     #                                           minsup_count=min_sup_count,
#     #                                           max_pattern_len=max_len,
#     #                                           min_pattern_len=min_len,
#     #                                           k=k)
#     print()
#
#     compare_fpgrowth_algorithms(trans_df=trans_df,
#                                 min_sup_count=min_sup_count,
#                                 min_len=min_len,
#                                 max_len=max_len,
#                                 k=k)
#
#
# if __name__ == '__main__':
#     main()

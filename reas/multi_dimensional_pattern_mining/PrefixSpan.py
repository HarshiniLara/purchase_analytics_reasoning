from collections import defaultdict
import time
import pandas as pd


# class PrefixSpan:
#     def __init__(self, db, minsup):
#         self.db = db
#         self.minsup = minsup
#         self.results = []
#
#     def find_sequence_patterns(self):
#         self.frequent_rec([], [(i, -1) for i in range(len(self.db))])
#
#     def frequent_rec(self, patt, mdb):
#         self.results.append((len(mdb), patt))
#         print("resssssss" ,self.results)
#
#         occurs = defaultdict(list)
#         for (i, startpos) in mdb:
#             seq = self.db[i]
#             for j in range(startpos + 1, len(seq)):
#                 l = occurs[seq[j]]
#                 if len(l) == 0 or l[-1][0] != i:
#                     l.append((i, j))
#         print(f"occurs >> {occurs}")
#         for (c, newmdb) in occurs.items():
#             if len(newmdb) >= self.minsup:
#                 self.frequent_rec(patt + [c], newmdb)

class PrefixSpan:
    def __init__(self, db, minsup):
        self.db = db
        self.minsup = minsup
        self.results = []

    def find_sequence_patterns(self) -> pd.DataFrame:
        self.recursive_search([], [(i, -1) for i in range(len(self.db))])
        return pd.DataFrame(self.results, columns=['pattern', 'support'])

    def recursive_search(self, pattern, index_list):
        # here pattern position list contains first occurrence of this pattern in each row
        frequency = len(index_list)
        # add result pattern with frequency
        if len(pattern) > 1:
            self.results.append((pattern, frequency))
        occurrence_position_of_each_pattern = defaultdict(list)
        # fill occurrence_position_of_each_pattern with unique pattern and its first occurrence in each row
        for row, start_index in index_list:  # iterating each rows
            row_sequence = self.db[row]
            for index in range(start_index + 1, len(row_sequence)):
                current_sequence = occurrence_position_of_each_pattern[row_sequence[index]]
                if len(current_sequence) == 0 or current_sequence[-1][0] != row:
                    current_sequence.append((row, index))
        # call recursively each pattern with adding remaining items if support is > min support
        for sequence, new_index_list in occurrence_position_of_each_pattern.items():
            if len(new_index_list) >= self.minsup:
                self.recursive_search(pattern + [sequence], new_index_list)

    def get_post_processed_results(self):
        result = []
        for seq, support in sorted(self.results, key=lambda x: len(x[0]), reverse=True):
            if not any(all(item in result_seq for item in seq) for result_seq, _ in result):
                result.append((seq, support))
        return result


data = [
    ['business', 'boston', 'middle', 'b', 'c', 'b', 'a'],
    ['professional', 'chicago', 'young', 'b', 'c', 'f'],
    ['business', 'chicago', 'middle', 'a', 'a', 'b', 'f'],
    ['education', 'atlanta', 'retired', 'b', 'c', 'e']
]
# data = [['business', 'boston', 'middle'],
#          ['professional', 'chicago', 'young'],
#          ['business', 'chicago', 'middle'],
#          ['education', 'atlanta', 'retired']]
# data = [
#     'a c d',
#     'a b c',
#     'c b a',
#     'a a b'
# ]
# minsup = 2
# length = 2
#
#
# p = pyprefixspan(data,minsup,3)
# print(vars(p))
# t1 = time.time()
# p.run()
# t2 = time.time()
#
# print(f"time taken :: {t2 - t1} \nresult - {p.result}")

# ps = PrefixSpan(data, 2)
# t3 = time.time()
# res = ps.find_sequence_patterns()
# t4 = time.time()
# print(f"time taken :: {t4 - t3} \nresult -> \n{res}")

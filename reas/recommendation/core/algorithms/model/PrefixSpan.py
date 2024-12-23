"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   08/08/23

"""
import logging

import pandas as pd
from collections import defaultdict

from src.PurchaseAnalytics.reas.recommendation.utils import Constants


class PrefixSpan:
    def __init__(self, db, minsup):
        self.db = db
        self.minsup = minsup
        self.results = []

    def find_sequence_patterns(self):
        self.frequent_rec([], [(i, -1) for i in range(len(self.db))])

    def frequent_rec(self, patt, mdb):
        self.results.append((len(mdb), patt))
        if len(self.results) > 3000:
            return self.results

        occurs = defaultdict(list)
        for (i, startpos) in mdb:
            seq = self.db[i]
            for j in range(startpos + 1, len(seq)):
                l = occurs[seq[j]]
                if len(l) == 0 or l[-1][0] != i:
                    l.append((i, j))

        for (c, newmdb) in occurs.items():
            if len(newmdb) >= self.minsup:
                self.frequent_rec(patt + [c], newmdb)

    def results_to_dataframe(self):
        data = []
        for length, pattern in self.results:
            if len(pattern) > 1:  # Check if the length of the pattern is greater than 1
                data.append({Constants.MODIFIEDPREFIXSPAN_PRODUCT_COLUMN: pattern, Constants.FREQUENCY_COLUMN: length})
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values(by=Constants.FREQUENCY_COLUMN, ascending=False)  # Sort by 'Support' in descending order
            return df
        else:
            return None

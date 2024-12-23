from math import *

import numpy as np
from scipy.spatial import distance


class NumericalSimilarity:
    def __init__(self):
        pass

    def euclideanDistance(self, A, B):
        return distance.euclidean(A, B)

    def euclideanSimilarity(self, A, B):
        return 1 / (1 + distance.euclidean(A, B))
        # return distance.euclidean(A, B)

    def manhattanSimilarity(self, A, B):
        return 1 / (1 + distance.cityblock(A, B))

    def canberraSimilarity(self, A, B):
        return 1 / (1 + distance.canberra(A, B))

    def braycurtisSimilarity(self, A, B):
        return 1 / (1 + distance.braycurtis(A, B))

    def chebyshevSimilarity(self, A, B):
        return 1 / (1 + distance.chebyshev(A, B))

    def jensenshannonSimilarity(self, A, B):
        return 1 / (1 + distance.jenshannon(A, B))

    def mahalanobisSimilarity(self, A, B):
        return 1 / (1 + distance.masalanobis(A, B))

    def minkowskiSimilarity(self, A, B):
        return 1 / (1 + distance.minkowski(A, B))

    def standardEuclideanSimilarity(self, A, B):
        return 1 / (1 + distance.seuclidean(A, B))

    def squaredEuclideanSimilarity(self, A, B):
        return 1 / (1 + distance.sqeuclidean(A, B))


class CategoricalSimilarity:
    def __init__(self):
        pass

    def cosineSimilarity(self, A, B):
        return 1 / (1 + distance.cosine(A, B))

    def correlationSimilarity(self, A, B):
        return 1 / (1 + distance.correlation(A, B))

    def jaccardSimilarity(self, list1, list2):
        return 1 / (1 + distance.jaccard(list1, list2))

    def hammingSimilarity(self, A, B):
        return 1 / (1 + distance.hamming(A, B))

    def Frequency_table(self, data):
        num_cat = []
        for col_num in range(len(data.columns)):
            col_name = data.columns[col_num]
            categories = list(data[col_name].unique())
            num_cat.append(len(categories))  # change len to max
        r = data.shape[0]
        s = data.shape[1]
        freq_table = np.zeros(shape=(max(num_cat), s))
        for i in range(s):
            for j in range(num_cat[i]):
                count = []
                for num in range(0, r):
                    count.append(0)
                for k in range(0, r):
                    if data.iat[k, i] - 1 == j:
                        count[k] = 1
                    else:
                        count[k] = 0
                freq_table[j][i] = sum(count)
        # print(freq_table)
        return freq_table

    def Overlap(self, data):
        r = data.shape[0]
        s = data.shape[1]
        agreement = []
        for i in range(s):
            agreement.append(0)
        overlap = np.zeros(shape=(r, r))
        for i in range(r - 1):
            for j in range(1 + i, r):
                for k in range(s):
                    if data.iat[i, k] == data.iat[j, k]:
                        agreement[k] = 1
                    else:
                        agreement[k] = 0
                    overlap[i][j] = 1 - 1 / s * (sum(agreement))
                    overlap[j][i] = overlap[i][j]
        return overlap

    def Eskin(self, data):
        r = data.shape[0]
        s = data.shape[1]
        num_cat = data.nunique().values
        agreement = np.zeros(s)
        eskin = np.zeros(shape=(r, r))
        for i in range(r - 1):
            for j in range(1 + i, r):
                for k in range(s):
                    if data.iat[i, k] == data.iat[j, k]:
                        agreement[k] = 1
                    else:
                        agreement[k] = num_cat[k] ** 2 / (num_cat[k] ** 2 + 2)
                eskin[i][j] = (s / sum(agreement)) - 1
                eskin[j][i] = eskin[i][j]
        return eskin

    def IOF(self, data):
        data = data.astype("int")
        r = data.shape[0]
        s = data.shape[1]
        freq_table = self.Frequency_table(data)
        agreement = []
        for i in range(s):
            agreement.append(0)
        iof = np.zeros(shape=(r, r))
        for i in range(r - 1):
            for j in range(1 + i, r):
                for k in range(s):
                    c = data.iat[i, k] - 1
                    d = data.iat[j, k] - 1
                    if data.iat[i, k] == data.iat[j, k]:
                        agreement[k] = 1
                    else:
                        if freq_table[c][k] == 0 or freq_table[d][k] == 0:
                            agreement[k] = 0
                        else:
                            agreement[k] = 1 / (
                                1
                                + (np.log(freq_table[c][k]) * np.log(freq_table[d][k]))
                            )

                    iof[i][j] = (s / sum(agreement)) - 1
                    iof[j][i] = iof[i][j]
        return iof

    def OF(self, data):
        data = data.astype("int")
        r = data.shape[0]
        s = data.shape[1]
        freq_table = self.Frequency_table(data)
        agreement = []
        for i in range(s):
            agreement.append(0)
        of = np.zeros(shape=(r, r))
        for i in range(r - 1):
            for j in range(1 + i, r):
                for k in range(s):
                    c = data.iat[i, k] - 1
                    d = data.iat[j, k] - 1
                    if data.iat[i, k] == data.iat[j, k]:
                        agreement[k] = 1
                    else:
                        if freq_table[c][k] == 0 or freq_table[d][k] == 0:
                            agreement[k] = 0
                        else:
                            agreement[k] = 1 / (
                                1
                                + (np.log(freq_table[c][k]) * np.log(freq_table[d][k]))
                            )
                    of[i][j] = (s / sum(agreement)) - 1
                    of[j][i] = of[i][j]
        return of

    def Lin(self, data):
        data = data.astype("int")
        r = data.shape[0]
        s = data.shape[1]
        freq_table = self.Frequency_table(data)
        freq_rel = freq_table / r
        agreement = []
        for i in range(s):
            agreement.append(0)
        lin = np.zeros(shape=(r, r))
        weights = []
        for i in range(s):
            weights.append(0)
        for i in range(r - 1):
            for j in range(1 + i, r):
                for k in range(s):
                    c = data.iat[i, k] - 1
                    d = data.iat[j, k] - 1
                    if data.iat[i, k] == data.iat[j, k]:
                        agreement[k] = 2 * np.log(freq_rel[c][k])
                    else:
                        agreement[k] = 2 * np.log(freq_rel[c][k] + freq_rel[d][k])
                        weights[k] = np.log(freq_rel[c][k]) + np.log(freq_rel[d][k])
                    if i == j:
                        lin[i][j] = 0
                    else:
                        lin[i][j] = 1 / (1 / sum(weights) * (sum(agreement))) - 1
                        lin[j][i] = lin[i][j]
        return lin

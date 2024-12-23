from numpy import ceil
from scipy.stats import variation


def find_1d_clusters(points):
    clusters = []
    eps = ceil(min(points) * 0.1)
    points_sorted = sorted(points)
    curr_point = points_sorted[0]
    curr_cluster = [curr_point]
    for point in points_sorted[1:]:
        if point <= curr_point + eps:
            curr_cluster.append(point)
        else:
            clusters.append(curr_cluster)
            curr_cluster = [point]
        curr_point = point
    clusters.append(curr_cluster)
    return clusters


def is_sequence(points):
    count_of_cycle_components = []
    c = find_1d_clusters(points)
    flag = False
    if len(c) >= 2:
        for i in c:
            if len(i) >= 2:
                flag = True
            else:
                flag = False
    if flag:
        for i in c:
            count_of_cycle_components.append(len(i))
        if variation(count_of_cycle_components, axis=0) < 0.1:
            return 1
        else:
            return 0
    else:
        return -1

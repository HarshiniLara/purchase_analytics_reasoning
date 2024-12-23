import logging

import pandas as pd
import networkx as nx
import networkx.algorithms.community as nx_comm


def get_scored_community_for_user(f, Graph):
    users = []
    users_communities = {}
    list_communities = []
    for i in list(f):
        list_communities.append(list(i))
    for i in list_communities:
        for member in i:
            users.append(member)
    users = list(set(users))
    for i in users:
        Id = 1
        for j in list_communities:
            if i in j:
                community = j.copy()
                community.remove(i)
                if i not in users_communities.keys():
                    users_communities[i] = []
                    users_communities[i].append({"Id": Id, "Community": community})
                    Id += 1
                else:
                    users_communities[i].append({"Id": Id, "Community": community})
                    Id += 1
    for key in users_communities.keys():
        for community in users_communities[key]:
            weight = 0
            for member in community["Community"]:
                weight += list(Graph.get_edge_data(key, member, default={"weight": 0}).values())[0]
            community["Weight"] = weight
    return users_communities


def score(action):
    Action_score = {"view": 1, "comment": 2, "edit": 3}
    return Action_score[action.lower()]


def getCommunities(df):
    df["Score"] = df.apply(lambda row: score(row["Action"]), axis=1)
    df.drop(["Action"], axis=1, inplace=True)
    df = df.groupby(['Shared_By', 'Shared_To'])['Score'].agg('sum').reset_index()
    l = []
    for index, row in df.iterrows():
        if row["Shared_By"] > row["Shared_To"]:
            temp = row["Shared_By"]
            row["Shared_By"] = row["Shared_To"]
            row["Shared_To"] = temp
        l.append([row["Shared_By"], row["Shared_To"], row["Score"]])
    df = pd.DataFrame(l, columns=['Shared_By', 'Shared_To', "Score"])
    df = df.groupby(['Shared_By', 'Shared_To'])['Score'].agg('sum').reset_index()
    df = df.rename({'Score': 'weight'}, axis=1)
    Graph = nx.from_pandas_edgelist(df, "Shared_By", "Shared_To", "weight", nx.Graph())
    communities = nx_comm.k_clique_communities(Graph, k=3)
    return get_scored_community_for_user(communities, Graph), Graph


def updateGraph(G, df):
    logging.info(f"\n\n\n type {type(G), type(df)}\n\n\n")
    old_df = nx.to_pandas_edgelist(G)
    old_df = old_df.rename({'source': 'Shared_By', "target": "Shared_To"}, axis=1)
    df["Score"] = df.apply(lambda row: score(row["Action"]), axis=1)
    df.drop(["Action"], axis=1, inplace=True)
    df = df.rename({'Score': 'weight'}, axis=1)
    df = df.append(old_df).reset_index()
    df = df.groupby(['Shared_By', 'Shared_To'])['weight'].agg('sum').reset_index()
    l = []
    for index, row in df.iterrows():
        if row["Shared_By"] > row["Shared_To"]:
            temp = row["Shared_By"]
            row["Shared_By"] = row["Shared_To"]
            row["Shared_To"] = temp
        l.append([row["Shared_By"], row["Shared_To"], row["weight"]])
    df = pd.DataFrame(l, columns=['Shared_By', 'Shared_To', "weight"])
    df = df.groupby(['Shared_By', 'Shared_To'])['weight'].agg('sum').reset_index()
    Graph = nx.from_pandas_edgelist(df, "Shared_By", "Shared_To", "weight", nx.Graph())
    communities = nx_comm.k_clique_communities(Graph, k=3)
    return get_scored_community_for_user(communities, Graph), Graph


def remove_nodes(G, list_of_nodes):
    for node in list_of_nodes:
        G.remove_node(node)
    return G

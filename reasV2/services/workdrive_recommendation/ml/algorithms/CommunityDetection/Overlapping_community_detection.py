import logging

import pandas as pd
import networkx as nx
import networkx.algorithms.community as nx_comm

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.CommunityDetection import \
    Community_Detection_Constants


class CommunityDetection:
    @staticmethod
    def get_scored_community_for_users(list_communities, Graph):
        """
        Get scored communities for each user.

        Args:
        - list_communities (list): List of communities.
        - Graph (networkx.Graph): Graph representing relationships.

        Returns:
        - dict: Dictionary containing scored communities for each user.
        """
        users = []
        users_communities = {}
        if list_communities is None:
            return users_communities
        for community in list_communities:
            for member in community:
                users.append(member)
        users = list(set(users))
        for user in users:
            Id = 1
            for community in list_communities:
                if user in community:
                    community = community.copy()
                    community.remove(user)
                    if user not in users_communities.keys():
                        users_communities[user] = []
                        users_communities[user].append(
                            {Community_Detection_Constants.ID: Id, Community_Detection_Constants.COMMUNITY: community})
                        Id += 1
                    else:
                        users_communities[user].append(
                            {Community_Detection_Constants.ID: Id, Community_Detection_Constants.COMMUNITY: community})
                        Id += 1
        for key in users_communities.keys():
            for community in users_communities[key]:
                weight = 0
                for member in community[Community_Detection_Constants.COMMUNITY]:
                    if member != key:
                        weight += \
                            list(Graph.get_edge_data(key, member,
                                                     default={Community_Detection_Constants.WEIGHT: 0}).values())[
                                0]
                community[Community_Detection_Constants.WEIGHT_KEY] = weight
        return users_communities

    @staticmethod
    def get_scored_community_id_for_users(list_communities, Graph):
        """
        Get scored communities for each user along with uniqueID mapping to each community.

        Args:
        - list_communities (list): List of communities.
        - Graph (networkx.Graph): Graph representing relationships.

        Returns:
        - dict: Dictionary containing scored communities for each user.
        - dict: Dictionary containing the uniqueID's for each community
        """
        logging.info(f"REAS :: Workdrive :: Identified community Length:: {len(list_communities)}")
        users = []
        users_communities = {}
        community_id_map = {}
        if list_communities is None:
            return users_communities
        for community in range(len(list_communities)):
            community_id_map[community + 1000] = list_communities[community]
            for member in list_communities[community]:
                users.append(member)
        users = list(set(users))
        for user in users:
            Id = 1
            for community in list_communities:
                if user in community:
                    community_id = find_key(community_id_map, community)
                    if user not in users_communities.keys():
                        users_communities[user] = []
                        users_communities[user].append(
                            {Community_Detection_Constants.ID: Id,
                             Community_Detection_Constants.COMMUNITY: community_id})
                        Id += 1
                    else:
                        users_communities[user].append(
                            {Community_Detection_Constants.ID: Id,
                             Community_Detection_Constants.COMMUNITY: community_id})
                        Id += 1
        for key in users_communities.keys():
            for community in users_communities[key]:
                weight = 0
                for member in community_id_map[community[Community_Detection_Constants.COMMUNITY]]:
                    weight += \
                        list(Graph.get_edge_data(key, member,
                                                 default={Community_Detection_Constants.WEIGHT: 0}).values())[
                            0]
                community[Community_Detection_Constants.WEIGHT_KEY] = weight
        return {"users_communities":users_communities, "community_id_map":community_id_map}

    @staticmethod
    def getCommunities(activity_df):
        """
        Get communities based on activity data.

        Args:
        - activity_df (DataFrame): DataFrame containing activity data.

        Returns:
        - list: List of detected communities.
        """
        activities = activity_df.copy()
        activities.rename(columns={Community_Detection_Constants.ACTION: Community_Detection_Constants.SCORE},
                          inplace=True)
        return CommunityDetection.detect_communities(activities)

    @staticmethod
    def updateGraph(G, activity_df):
        """
        Update the graph with new activity data and updates the communities.

        Args:
        - G (networkx.Graph): Graph to be updated.
        - activity_df (DataFrame): New activity data.

        Returns:
        - tuple: Updated communities and graph.
        """
        old_activities = nx.to_pandas_edgelist(G)
        old_activities = old_activities.rename(
            {Community_Detection_Constants.SOURCE: Community_Detection_Constants.SHARED_BY,
             Community_Detection_Constants.TARGET: Community_Detection_Constants.SHARED_TO,
             Community_Detection_Constants.WEIGHT: Community_Detection_Constants.SCORE},
            axis=1)
        activities = activity_df.copy()
        activities.rename(columns={Community_Detection_Constants.ACTION: Community_Detection_Constants.SCORE},
                          inplace=True)
        activities = pd.concat([activities, old_activities], ignore_index=True)
        return CommunityDetection.detect_communities(activities)

    @staticmethod
    def remove_nodes(G, list_of_nodes, communities):
        """
        Remove nodes from the graph and communities.

        Args:
        - G (networkx.Graph): Graph to be updated.
        - list_of_nodes (list): Nodes to be removed.
        - communities (list): List of communities.

        Returns:
        - tuple: Updated communities and graph.
        """
        for node in list_of_nodes:
            G.remove_node(node)
            for community in communities:
                if node in community:
                    community.remove(node)
        return communities, G

    @staticmethod
    def detect_communities(activities):
        """
        Detect communities based on activity data.

        Args:
        - activities (DataFrame): DataFrame containing activity data.

        Returns:
        - tuple: Detected communities and graph.
        """
        try:
            activities = \
                activities.groupby([Community_Detection_Constants.SHARED_BY, Community_Detection_Constants.SHARED_TO])[
                    Community_Detection_Constants.SCORE].agg(
                    Community_Detection_Constants.SUM).reset_index()
            l = []
            for index, row in activities.iterrows():
                if row[Community_Detection_Constants.SHARED_BY] > row[Community_Detection_Constants.SHARED_TO]:
                    temp = row[Community_Detection_Constants.SHARED_BY]
                    row[Community_Detection_Constants.SHARED_BY] = row[Community_Detection_Constants.SHARED_TO]
                    row[Community_Detection_Constants.SHARED_TO] = temp
                l.append([row[Community_Detection_Constants.SHARED_BY], row[Community_Detection_Constants.SHARED_TO],
                          row[Community_Detection_Constants.SCORE]])
            activities_rearranged = pd.DataFrame(l, columns=[Community_Detection_Constants.SHARED_BY,
                                                             Community_Detection_Constants.SHARED_TO,
                                                             Community_Detection_Constants.SCORE])
            activities_rearranged = activities_rearranged.groupby(
                [Community_Detection_Constants.SHARED_BY, Community_Detection_Constants.SHARED_TO])[
                Community_Detection_Constants.SCORE].agg(Community_Detection_Constants.SUM).reset_index()
            activities_rearranged = activities_rearranged.rename(
                {Community_Detection_Constants.SCORE: Community_Detection_Constants.WEIGHT}, axis=1)
            Graph = nx.from_pandas_edgelist(activities_rearranged, Community_Detection_Constants.SHARED_BY,
                                            Community_Detection_Constants.SHARED_TO,
                                            Community_Detection_Constants.WEIGHT,
                                            nx.Graph())
            communities = nx_comm.k_clique_communities(Graph, k=3)
            list_of_communities = []
            for community in list(communities):
                list_of_communities.append(list(community))
            return list_of_communities, Graph
        except Exception as e:
            print(f"Error occurred: {e}")
            return None, None


def find_key(dictionary, value):
    for key, val in dictionary.items():
        if val == value:
            return key
    return None

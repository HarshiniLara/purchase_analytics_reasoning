from collections import defaultdict
import random
import src.PurchaseAnalytics.reas_new.core.utils.constants as const

class Graph:
    def __init__(self):
        self.user_nodes = set()
        self.edges = defaultdict(set)
        self.product_nodes = set()

    def add_node(self, node):
        """
        Add a node to the graph.

        Parameters:
        - node (Node): Node object to add.

        Returns:
        - None
        """
        if node.node_type == const.USER_NODE_TYPE:
            self.user_nodes.add(node)
        elif node.node_type == const.PRODUCT_NODE_TYPE:
            self.product_nodes.add(node)
        else:
            raise ValueError("Error: Node type must be user_node or product_node.")

    def add_edge(self, node1, node2):
        """
        Add an edge between two nodes in the graph.

        Parameters:
        - node1 (Node): First node.
        - node2 (Node): Second node.

        Returns:
        - None
        """
        self.edges[node1].add(node2)
        self.edges[node2].add(node1)

    def random_walk(self, start, depth, weight_fun):
        """
        Perform a random walk starting from a given node.

        Parameters:
        - start (Node): Starting node for the random walk.
        - depth (int): Depth of the random walk.
        - weight_fun (function): Function to compute edge weights.

        Returns:
        - List: List of nodes visited during the random walk.
        """
        current_node = start
        walk = [current_node]

        for _ in range(depth):
            neighbors = list(self.edges[current_node])
            if not neighbors:
                break
            probabilities = [weight_fun(current_node, neighbor) for neighbor in neighbors]
            next_node = random.choices(neighbors, weights=probabilities, k=1)[0]
            walk.append(next_node)
            current_node = next_node

        return walk


class Node:
    """
    A class representing a node in a graph.

    Attributes:
    - value: Value of the node.
    - node_type: Type of the node.
    - embed (list): Embedding of the node.

    Methods:
    """
    def __init__(self,
                 value,
                 node_type,
                 embed=[]):
        self.value = value
        self.node_type = node_type
        self.embed = embed

    def __eq__(self, other):
        return self.value == other.value

    def __hash__(self):
        return hash(self.value)



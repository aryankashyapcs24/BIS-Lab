#Ant Colony Optimization
import numpy as np
import random
import matplotlib.pyplot as plt
import networkx as nx

class ACOPacketRouter:
    def __init__(self, adjacency_matrix, alpha=1.0, beta=2.0, evaporation_rate=0.1, Q=100.0):
        self.matrix = np.array(adjacency_matrix, dtype=float)
        self.num_nodes = len(adjacency_matrix)
        self.alpha = alpha
        self.beta = beta
        self.evaporation_rate = evaporation_rate
        self.Q = Q

        self.pheromones = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i != j and self.matrix[i][j] < np.inf:
                    self.pheromones[i][j] = 1.0

        # Heuristic: inverse of link delay
        self.eta = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i != j and self.matrix[i][j] < np.inf and self.matrix[i][j] > 0:
                    self.eta[i][j] = 1.0 / self.matrix[i][j]

    def _select_next_node(self, current_node, visited):
        unvisited = [n for n in range(self.num_nodes)
                     if n not in visited and self.matrix[current_node][n] < np.inf]

        if not unvisited:
            return None

        probabilities = []
        for n in unvisited:
            tau = self.pheromones[current_node][n] ** self.alpha
            eta = self.eta[current_node][n] ** self.beta
            probabilities.append(tau * eta)

        total_prob = sum(probabilities)
        if total_prob == 0:
            probabilities = [1.0 / len(unvisited)] * len(unvisited)
        else:
            probabilities = [p / total_prob for p in probabilities]

        return np.random.choice(unvisited, p=probabilities)

    def find_route(self, source, destination, num_ants=20, max_iterations=50):
        best_path = None
        best_delay = float('inf')

        for iteration in range(max_iterations):
            ant_paths = []
            ant_delays = []

            for ant in range(num_ants):
                current = source
                visited = [current]
                path_delay = 0.0

                while current != destination:
                    next_node = self._select_next_node(current, visited)
                    if next_node is None:
                        break

                    path_delay += self.matrix[current][next_node]
                    visited.append(next_node)
                    current = next_node

                if current == destination:
                    ant_paths.append(visited)
                    ant_delays.append(path_delay)

                    if path_delay < best_delay:
                        best_delay = path_delay
                        best_path = visited

            # Evaporate pheromones
            self.pheromones *= (1.0 - self.evaporation_rate)

            # Deposit new pheromones
            for path, delay in zip(ant_paths, ant_delays):
                deposit = self.Q / delay
                for i in range(len(path) - 1):
                    u, v = path[i], path[i+1]
                    self.pheromones[u][v] += deposit

        return best_path, best_delay


def plot_network_topology(adjacency_matrix, best_path=None):
    G = nx.Graph()
    num_nodes = len(adjacency_matrix)

    for i in range(num_nodes):
        G.add_node(i)

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            weight = adjacency_matrix[i][j]
            if weight < float('inf') and weight > 0:
                G.add_edge(i, j, weight=int(weight))

    pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(10, 7))

    path_edges = []
    if best_path:
        path_edges = list(zip(best_path[:-1], best_path[1:]))

    regular_edges = [edge for edge in G.edges() if edge not in path_edges and (edge[1], edge[0]) not in path_edges]

    nx.draw_networkx_nodes(G, pos, node_size=1200, node_color='lightblue', edgecolors='black')
    nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold')
    nx.draw_networkx_edges(G, pos, edgelist=regular_edges, width=2, edge_color='gray', style='dashed')

    if path_edges:
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, width=4, edge_color='crimson')

    edge_labels = nx.get_edge_attributes(G, 'weight')
    formatted_labels = {k: f"{v} ms" for k, v in edge_labels.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=formatted_labels, font_size=10)

    plt.title("Network Topology with Link Latencies\n(Red = ACO Optimal Path)", fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("../Output/3_AntColonyOptimisation_graph.png")
    plt.show()


if __name__ == "__main__":
    INF = float('inf')

    # Adjacency matrix (link delays in ms)
    network_topology = [
        # 0    1    2    3    4    5
        [ 0,  10,  15, INF, INF, INF],  # Node 0
        [10,   0,   5,  25,   8, INF],  # Node 1
        [15,   5,   0,  10, INF, INF],  # Node 2
        [INF, 25,  10,   0,   2,   4],  # Node 3
        [INF,  8, INF,   2,   0,  12],  # Node 4
        [INF, INF, INF,   4,  12,   0]   # Node 5
    ]

    source_node = 0
    dest_node = 5

    aco_router = ACOPacketRouter(
        adjacency_matrix=network_topology,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.2,
        Q=100.0
    )

    path, latency = aco_router.find_route(source=source_node, destination=dest_node)

    print(f"Optimal Network Route from Router {source_node} to Router {dest_node}:")
    print(f"Path: {' -> '.join(map(str, path))}")
    print(f"Total Link Latency: {latency} ms")

    plot_network_topology(network_topology, best_path=path)

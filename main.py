from solver import BranchAndPrice
import numpy as np
import time

def generate_distance_matrix(n_nodes):
    """Generate a symmetric distance matrix for the problem"""
    np.random.seed(42)  # For reproducibility
    coordinates = np.random.rand(n_nodes, 2) * 100
    dist = np.zeros((n_nodes, n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            dist[i,j] = int(np.linalg.norm(coordinates[i] - coordinates[j]))
    return dist


if __name__ == "__main__":
    np.random.seed(42)
    n_customers = 15
    vehicle_capacity = 10
    distance_matrix = generate_distance_matrix(n_customers + 1)
    demands = np.random.randint(1, 10, size=n_customers)

    start_time = time.time()
    branch_and_price = BranchAndPrice(n_customers + 1, vehicle_capacity, demands, distance_matrix)
    branch_and_price.solve()
    print('Total time:', time.time() - start_time)


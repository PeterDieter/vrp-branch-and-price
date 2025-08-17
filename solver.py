from highspy import Highs, ObjSense, HighsModelStatus, HighsOptions, kHighsInf
from collections import deque, defaultdict
import numpy as np

class BranchAndPrice:
    """
    A class to solve the Capacitated Vehicle Routing Problem (CVRP) using
    Branch and Price, which combines Column Generation with Branch and Bound.
    This implementation uses a Ryan-Foster branching rule for improved performance.
    """
    def __init__(self, n_nodes, vehicle_capacity, demands, distance_matrix):
        """
        Initializes the BranchAndPrice solver.

        Args:
            n_nodes (int): The total number of nodes, including the depot (node 0).
            vehicle_capacity (float): The maximum capacity of each vehicle.
            demands (list): A list of demands for each customer, indexed from 0.
                            Note: demands[0] corresponds to customer 1, and so on.
            distance_matrix (np.ndarray): A 2D NumPy array representing the distance
                                          between each pair of nodes.
        """
        self.n_nodes = n_nodes
        self.vehicle_capacity = vehicle_capacity
        self.demands = demands
        self.distance_matrix = distance_matrix
        self.n_customers = n_nodes - 1  # Exclude depot
        self._next_col_id = 0  # To generate unique route IDs

    def solve_rmp(self, routes):
        """
        Solves the Restricted Master Problem (RMP) for a given set of routes.
        
        The RMP is a set-covering problem that determines the best combination of
        available routes to serve all customers at the minimum total cost. This is
        a linear programming relaxation, meaning route variables are continuous.

        Args:
            routes (dict): A dictionary where keys are route IDs and values are
                           dictionaries containing route information ('tour', 'length', etc.).
        
        Returns:
            tuple: A tuple containing:
                - true_obj_val (float or None): The objective value of the solution.
                - duals (np.ndarray or None): The dual variables associated with
                                               the customer constraints.
                - route_col_values (np.ndarray or None): The fractional values of the
                                                         route variables in the solution.
                - is_artificial_active (bool): True if any artificial variables are
                                               in the solution, indicating infeasibility.
                - status (HighsModelStatus): The status of the Highs model run.
        """
        model = Highs()
        opts = HighsOptions()
        opts.output_flag = False
        model.passOptions(opts)
        
        route_list = list(routes.values())
        n_routes = len(routes)
        n_customers = self.n_customers

        # Artificial variables ensure the RMP is always feasible
        n_artificial_vars = n_customers
        M_COST = 10000.0  # A large penalty
        n_total_vars = n_routes + n_artificial_vars
        
        # Add variables for routes (y_k)
        if n_routes > 0:
            model.addVars(n_routes, np.zeros(n_routes), np.full(n_routes, np.inf))
            model.changeColsCost(n_routes, np.arange(n_routes, dtype=np.int32), np.array([r['length'] for r in route_list]))

        # Add artificial variables (a_j) with a high cost
        model.addVars(n_artificial_vars, np.zeros(n_artificial_vars), np.full(n_artificial_vars, 1.0))
        artificial_var_indices = np.arange(n_routes, n_total_vars, dtype=np.int32)
        model.changeColsCost(n_artificial_vars, artificial_var_indices, np.full(n_artificial_vars, M_COST))

        model.changeObjectiveSense(ObjSense.kMinimize)
        
        # Set covering constraints: sum(y_k) + a_j >= 1 for each customer j
        for j in range(1, n_customers + 1):
            route_indices = [i for i, r in enumerate(route_list) if j in r['tour']]
            art_var_idx = n_routes + (j - 1)
            all_indices = route_indices + [art_var_idx]
            all_coeffs = np.ones(len(all_indices))
            model.addRow(1.0, kHighsInf, len(all_indices), np.array(all_indices, dtype=np.int32), all_coeffs)
    
        model.run()
        status = model.getModelStatus()
        
        if status != HighsModelStatus.kOptimal:
            return None, None, None, True, status

        solution = model.getSolution()
        all_col_values = solution.col_value
        
        route_col_values = all_col_values[:n_routes]
        artificial_col_values = all_col_values[n_routes:]
        duals = solution.row_dual
        
        # Calculate the true objective value without penalties
        true_obj_val = 0
        if n_routes > 0:
            true_obj_val = sum(route_list[i]['length'] * route_col_values[i] for i in range(n_routes))

        # Check if any artificial variable is active
        is_artificial_active = sum(artificial_col_values) > 1e-6

        return true_obj_val, duals, route_col_values, is_artificial_active, status

    def solve_rmp_as_mip(self, routes):
        """
        Solves the RMP with integer constraints on route variables to find a
        feasible integer solution (upper bound) for the current set of columns.

        Args:
            routes (dict): A dictionary of available routes.

        Returns:
            tuple: A tuple containing:
                - true_obj_val (float or None): The objective value of the integer solution.
                - route_sols (np.ndarray or None): The integer values (0 or 1) of the
                                                   route variables in the solution.
                - is_infeasible (bool): True if the MIP is infeasible or if the solution
                                        contains artificial variables.
        """
        model = Highs()
        opts = HighsOptions()
        opts.output_flag = False
        model.passOptions(opts)

        route_list = list(routes.values())
        n_routes = len(routes)
        if n_routes == 0:
            return None, None, True # No routes to form a solution

        n_customers = self.n_customers
        n_artificial_vars = n_customers
        M_COST = 10000.0
        n_total_vars = n_routes + n_artificial_vars
        
        # Add integer variables for routes (y_k)
        model.addVars(n_routes, np.zeros(n_routes), np.full(n_routes, np.inf))
        model.changeColsCost(n_routes, np.arange(n_routes, dtype=np.int32), np.array([r['length'] for r in route_list]))
        model.changeColsIntegrality(n_routes, np.arange(n_routes, dtype=np.int32), np.full(n_routes, 1, dtype=np.int32))

        # Add artificial variables (a_j) with a high cost
        model.addVars(n_artificial_vars, np.zeros(n_artificial_vars), np.full(n_artificial_vars, 1.0))
        artificial_var_indices = np.arange(n_routes, n_total_vars, dtype=np.int32)
        model.changeColsCost(n_artificial_vars, artificial_var_indices, np.full(n_artificial_vars, M_COST))

        model.changeObjectiveSense(ObjSense.kMinimize)
        
        for j in range(1, n_customers + 1):
            route_indices = [i for i, r in enumerate(route_list) if j in r['tour']]
            art_var_idx = n_routes + (j - 1)
            all_indices = route_indices + [art_var_idx]
            all_coeffs = np.ones(len(all_indices))
            model.addRow(1.0, kHighsInf, len(all_indices), np.array(all_indices, dtype=np.int32), all_coeffs)
        
        model.run()
        status = model.getModelStatus()
        
        if status != HighsModelStatus.kOptimal:
            return None, None, True

        solution = model.getSolution()
        col_values = solution.col_value
        route_sols = col_values[:n_routes]
        artificial_sols = col_values[n_routes:]
        
        is_artificial_active = sum(artificial_sols) > 1e-6
        if is_artificial_active:
            return None, None, True # Solution is not feasible for the original problem

        # Calculate true objective value
        true_obj_val = sum(route_list[i]['length'] * route_sols[i] for i in range(n_routes))
        return true_obj_val, route_sols, False

    def _find_subtours(self, adj_matrix, tol=0.5):
        """
        Finds all subtours in a solution given by an adjacency matrix.

        This is used in the pricing problem to identify and eliminate cycles
        that do not include the depot.

        Args:
            adj_matrix (np.ndarray): The adjacency matrix representing the solution.
            tol (float): A tolerance for considering a variable to be 'on'.
        
        Returns:
            list: A list of lists, where each inner list represents a subtour
                  (a connected component of nodes).
        """
        adj_bin = (adj_matrix > tol).astype(int)
        
        # Find all nodes that are part of any tour
        active_nodes = [i for i in range(self.n_nodes) if adj_bin[i, :].sum() > 0 or adj_bin[:, i].sum() > 0]
        if not active_nodes:
            return []

        visited = set()
        subtours = []
        for start_node in active_nodes:
            if start_node not in visited:
                component = []
                q = [start_node]
                visited.add(start_node)
                head = 0
                while head < len(q):
                    current_node = q[head]
                    head += 1
                    component.append(current_node)
                    # Find neighbors in an undirected sense for component finding
                    successors = np.where(adj_bin[current_node, :] == 1)[0]
                    predecessors = np.where(adj_bin[:, current_node] == 1)[0]
                    
                    for neighbor in np.concatenate((successors, predecessors)):
                        if neighbor not in visited:
                            visited.add(neighbor)
                            q.append(neighbor)
                subtours.append(component)
        return subtours

    def pricing_problem(self, duals, separate_pairs, together_pairs):
        """
        Solves the pricing problem, also known as an Elementary Shortest Path
        Problem with Resource Constraints (ESPPRC) as a MIP. It finds a new route with
        the most negative reduced cost. Subtour elimination constraintsre lazily added.

        Args:
            duals (np.ndarray): The dual variables from the RMP.
            separate_pairs (list): A list of customer pairs (c1, c2) that must
                                   not be in the same tour.
            together_pairs (list): A list of customer pairs (c1, c2) that must
                                   be in the same tour.

        Returns:
            tuple: A tuple containing:
                - new_route (list or None): The tour of the new route found.
                - length (float or None): The length of the new route.
                - load (float or None): The load of the new route.
                - status (str): A string indicating the result ('found', 'optimal', 'infeasible').
        """
        distance_matrix_new = self.distance_matrix.copy().astype(float)
        
        if len(duals) == self.n_customers:
            for j in range(1, self.n_nodes):
                distance_matrix_new[:, j] -= duals[j-1]
        
        cost_vector = distance_matrix_new.flatten() 
        indices = np.arange(self.n_nodes * self.n_nodes).reshape(self.n_nodes, self.n_nodes)

        model = Highs()
        opts = HighsOptions()
        opts.output_flag = False
        model.passOptions(opts)
        
        num_x_vars = self.n_nodes * self.n_nodes
        model.addVars(num_x_vars, np.zeros(num_x_vars), np.ones(num_x_vars))
        model.changeColsCost(num_x_vars, np.arange(num_x_vars), cost_vector)
        model.changeColsIntegrality(num_x_vars, np.arange(num_x_vars), np.full(num_x_vars, 1, dtype=np.int32))
        
        num_z_vars = self.n_customers
        z_start_index = num_x_vars
        model.addVars(num_z_vars, np.zeros(num_z_vars), np.ones(num_z_vars))
        model.changeColsIntegrality(num_z_vars, np.arange(z_start_index, z_start_index + num_z_vars), np.full(num_z_vars, 1, dtype=np.int32))

        model.addRow(1, 1, self.n_nodes, indices[0, :], np.ones(self.n_nodes))
        model.addRow(1, 1, self.n_nodes, indices[:, 0], np.ones(self.n_nodes))
        model.addRow(0, self.vehicle_capacity, num_z_vars, np.arange(z_start_index, z_start_index + num_z_vars), self.demands)

        for j in range(1, self.n_nodes):
            in_arcs = indices[:, j]
            idx_in = np.append(in_arcs, z_start_index + j - 1)
            coeffs_in = np.append(np.ones(len(in_arcs)), -1)
            model.addRow(0, 0, len(idx_in), idx_in, coeffs_in)
            
            out_arcs = indices[j, :]
            idx_out = np.append(out_arcs, z_start_index + j - 1)
            coeffs_out = np.append(np.ones(len(out_arcs)), -1)
            model.addRow(0, 0, len(idx_out), idx_out, coeffs_out)
        
        for i in range(self.n_nodes):
            model.changeColBounds(indices[i, i], 0, 0)

        for pair in separate_pairs:
            c1, c2 = pair
            var_indices = [z_start_index + c1 - 1, z_start_index + c2 - 1]
            coeffs = [1.0, 1.0]
            model.addRow(0, 1.0, 2, np.array(var_indices, dtype=np.int32), np.array(coeffs))

        for pair in together_pairs:
            c1, c2 = pair
            var_indices = [z_start_index + c1 - 1, z_start_index + c2 - 1]
            coeffs = [1.0, -1.0]
            model.addRow(0.0, 0.0, 2, np.array(var_indices, dtype=np.int32), np.array(coeffs))
        
        model.changeObjectiveSense(ObjSense.kMinimize)

        # === NEW: Iterative Subtour Elimination Loop ===
        max_iterations = self.n_customers + 1 # A safeguard
        for iter_num in range(max_iterations):
            model.run()
            status = model.getModelStatus()
            
            if status != HighsModelStatus.kOptimal:
                return None, None, None, 'infeasible'
                
            solution = model.getSolution()
            x = np.array(solution.col_value)
            adj_flat = x[:self.n_nodes * self.n_nodes]
            adj_matrix = adj_flat.reshape((self.n_nodes, self.n_nodes))

            subtours = self._find_subtours(adj_matrix)
            
            if len(subtours) <= 1:
                break # Success: Found a single valid tour (or no tour)
            
            # Add subtour elimination constraints as cutting planes
            # print(f"    (Pricing iter {iter_num+1}) Found {len(subtours)} subtours. Adding cuts.")
            for subtour in subtours:
                if len(subtour) < self.n_nodes:
                    arc_indices = []
                    for i in subtour:
                        for j in subtour:
                            if i != j:
                                arc_indices.append(indices[i, j])
                    
                    if arc_indices:
                        coeffs = np.ones(len(arc_indices))
                        model.addRow(-kHighsInf, len(subtour) - 1.0, len(arc_indices), np.array(arc_indices, dtype=np.int32), coeffs)
        else: # This 'else' belongs to the 'for' loop
            print("Pricing subproblem failed: Max iterations reached, could not eliminate subtours.")
            return None, None, None, 'infeasible'
        # === End of Loop ===

        # Process the final, valid solution
        if model.getObjectiveValue() < -1e-9:
            solution = model.getSolution()
            x = np.array(solution.col_value)
            adj_flat = x[:self.n_nodes * self.n_nodes]
            adj_matrix = adj_flat.reshape((self.n_nodes, self.n_nodes))
            route, length, load = self.extract_one_route(adj_matrix, self.distance_matrix)
            return route, length, load, 'found'
        else:
            return None, None, None, 'optimal'

    def extract_one_route(self, adj_matrix, distance_matrix, depot=0, tol=0.5):
        """
        Extracts a single route from an adjacency matrix solution.

        Args:
            adj_matrix (np.ndarray): The adjacency matrix representing the tour.
            distance_matrix (np.ndarray): The matrix of distances between nodes.
            depot (int): The index of the depot node.
            tol (float): A tolerance for considering a variable to be 'on'.

        Returns:
            tuple: A tuple containing:
                - route (list): The list of nodes in the extracted route.
                - length (float): The total length of the route.
                - load (float): The total load of the route.
        """
        adj_bin = (adj_matrix > tol).astype(int)
        starts = np.where(adj_bin[depot, :] == 1)[0]
        if not starts.size: return [], 0, 0
        route, current, length, load = [depot], depot, 0, 0
        
        # Keep track of visited nodes to avoid infinite loops in case of errors
        visited_in_route = {depot}

        while True:
            next_nodes = np.where(adj_bin[current, :] == 1)[0]
            if not next_nodes.size: break
            
            next_node = int(next_nodes[0])
            
            length += distance_matrix[current, next_node]
            route.append(next_node)
            
            if next_node == depot: break # Tour complete
            
            if next_node in visited_in_route: break # Should not happen in a valid tour
            visited_in_route.add(next_node)
            
            current = next_node
            load += self.demands[current - 1] # demands are 0-indexed for customers 1..n
            
        return route, length, load

    def add_route(self, routes_dict, tour, length, load):
        """
        Adds a new route to the route dictionary with a unique ID.

        Args:
            routes_dict (dict): The dictionary to which the new route will be added.
            tour (list): The list of nodes in the new tour.
            length (float): The total length of the tour.
            load (float): The total load of the tour.
        """
        rid = self._next_col_id
        self._next_col_id += 1
        key = f"route{rid}"
        routes_dict[key] = {'tour': tour, 'length': float(length), 'id': rid, 'load': float(load)}
    
    def generate_initial_routes(self):
        """
        Generates a set of initial feasible routes using a nearest neighbor
        heuristic with capacity constraints. This provides a starting set of
        columns for the RMP.

        Returns:
            dict: A dictionary of initial routes. Returns an empty dictionary if
                  the problem is infeasible.
        """
        routes = {}
        unvisited = set(range(1, self.n_customers + 1))

        # Ensure all customers have a demand less than or equal to vehicle capacity
        for i in unvisited:
            if self.demands[i - 1] > self.vehicle_capacity:
                print(f"Error: Customer {i} demand ({self.demands[i-1]}) "
                      f"exceeds vehicle capacity ({self.vehicle_capacity}). Problem is infeasible.")
                return {}

        while unvisited:
            # Start a new route from the depot
            current_route = [0]
            current_load = 0
            
            while True:
                last_node_in_route = current_route[-1]
                
                # Find the nearest, feasible neighbor among unvisited customers
                nearest_neighbor = None
                min_distance = float('inf')

                for neighbor in unvisited:
                    neighbor_demand = self.demands[neighbor - 1]
                    if current_load + neighbor_demand <= self.vehicle_capacity:
                        distance = self.distance_matrix[last_node_in_route, neighbor]
                        if distance < min_distance:
                            min_distance = distance
                            nearest_neighbor = neighbor
                
                # If a feasible neighbor is found, add it to the route
                if nearest_neighbor is not None:
                    current_route.append(nearest_neighbor)
                    current_load += self.demands[nearest_neighbor - 1]
                    unvisited.remove(nearest_neighbor)
                else:
                    # No more customers can be added to this route, so break
                    break
            
            # Finalize the route by returning to the depot
            current_route.append(0)
            
            # Calculate total length and add the completed route
            route_length = sum(self.distance_matrix[current_route[i], current_route[i+1]] for i in range(len(current_route) - 1))
            self.add_route(routes, current_route, route_length, current_load)
            
        return routes

    def column_generation(self, tours, separate_pairs, together_pairs):
        """
        Manages the iterative process of solving the RMP and the pricing problem.
        The loop continues until no new routes with negative reduced cost can be found.

        Args:
            tours (dict): The initial set of routes for the RMP.
            separate_pairs (list): A list of customer pairs to be separated.
            together_pairs (list): A list of customer pairs to be grouped.

        Returns:
            tuple: A tuple containing:
                - tours (dict or None): The final set of routes.
                - lower_bound (float or None): The objective value of the final RMP.
                - primal_sol (np.ndarray or None): The final primal solution of the RMP.
                - is_integral (bool): True if the solution is integral, False otherwise.
        """
        last_rmp_info = {}
        
        while True:
            obj_value, duals, primal_sol, is_artificial_active, rmp_status = self.solve_rmp(tours)
            
            if rmp_status != HighsModelStatus.kOptimal:
                print(f"RMP failed with status {rmp_status}. Pruning node.")
                return None, None, None, True

            last_rmp_info = {
                'obj_value': obj_value,
                'primal_sol': primal_sol,
                'is_artificial_active': is_artificial_active
            }
            
            new_route, length, load, pp_status = self.pricing_problem(duals, separate_pairs, together_pairs)
            
            if pp_status == 'optimal' or pp_status == 'infeasible':
                break
            
            if pp_status == 'found':
                # Check for duplicate routes before adding
                is_duplicate = any(set(r['tour']) == set(new_route) for r in tours.values())
                if is_duplicate:
                    # print("Stopping column generation: duplicate route found.")
                    break
                self.add_route(tours, new_route, length, load)
        
        final_obj = last_rmp_info.get('obj_value')
        final_primal = last_rmp_info.get('primal_sol')
        final_artificial_active = last_rmp_info.get('is_artificial_active', True)

        if final_artificial_active:
            # This can happen if the pricing problem is infeasible under certain branching rules
            # print("Node might be infeasible: Customers remain uncovered after column generation.")
            return None, None, None, True
        
        if final_primal is None:
            return None, None, None, True 

        is_integral = all(abs(val - round(val)) < 1e-6 for val in final_primal)
        return tours, final_obj, final_primal, is_integral

    def find_customer_pair_to_branch_on(self, tours, primal_solution, separate_pairs, together_pairs):
        """
        Implements Ryan-Foster branching rule, ignoring pairs that have already
        been constrained to prevent conflicts. The rule selects a customer pair
        (c1, c2) that is most frequently together in the fractional routes of
        the current RMP solution.

        Args:
            tours (dict): The current set of routes.
            primal_solution (np.ndarray): The fractional solution from the RMP.
            separate_pairs (list): Pairs already constrained to be separate.
            together_pairs (list): Pairs already constrained to be together.

        Returns:
            tuple or None: The customer pair (c1, c2) to branch on, or None if
                           no suitable pair is found.
        """
        route_list = list(tours.values())
        constrained_pairs = {tuple(sorted(p)) for p in separate_pairs} | \
                            {tuple(sorted(p)) for p in together_pairs}

        pair_flows = defaultdict(float)
        if primal_solution is None:
             return None

        for i, y_val in enumerate(primal_solution):
            if y_val > 1e-6:
                tour_customers = set(c for c in route_list[i]['tour'] if c != 0)
                for c1 in tour_customers:
                    for c2 in tour_customers:
                        if c1 < c2:
                            pair_flows[(c1, c2)] += y_val
                            
        best_pair, min_dist_from_half = None, float('inf')
        for pair, flow in pair_flows.items():
            if tuple(sorted(pair)) in constrained_pairs:
                continue

            if abs(flow - round(flow)) > 1e-5:
                dist = abs(flow - 0.5)
                if dist < min_dist_from_half:
                    min_dist_from_half = dist
                    best_pair = pair
        
        return best_pair
    
    def _is_arc_in_tour(self, arc, tour):
        """
        Helper to check if an arc (u,v) is in a tour.

        Args:
            arc (tuple): A tuple (u, v) representing the start and end nodes of the arc.
            tour (list): The list of nodes in the tour.

        Returns:
            bool: True if the arc is in the tour, False otherwise.
        """
        u, v = arc
        return any(tour[i] == u and tour[i+1] == v for i in range(len(tour) - 1))

    def _are_customers_in_tour(self, pair, tour):
        """
        Checks if two customers are in the same tour.

        Args:
            pair (tuple): A tuple (c1, c2) of customer indices.
            tour (list): The list of nodes in the tour.

        Returns:
            bool: True if both customers are in the same tour, False otherwise.
        """
        c1, c2 = pair
        tour_customers = set(c for c in tour if c != 0)
        return c1 in tour_customers and c2 in tour_customers

    def solve(self):
        """
        Main method to run the entire Branch and Price algorithm.

        This method coordinates the column generation at the root node and then
        manages the Branch and Bound tree, exploring nodes, applying branching
        constraints, and updating the upper and lower bounds.
        """
        print("--- Solving Root Node with Column Generation ---")
        initial_routes = self.generate_initial_routes()
        
        if not initial_routes:
             print("Could not generate initial routes. Problem might be infeasible (e.g., demands > capacity).")
             return

        root_tours, root_lb, root_primal, is_integral = self.column_generation(initial_routes, [], [])
        
        if root_lb is None:
            print("Root node is infeasible. Problem cannot be solved.")
            return

        if is_integral:
            print(f"--- Optimal integral solution found at root node! Cost: {root_lb} ---")
            return
        
        upper_bound, best_solution_tours, best_primal_solution = float('inf'), None, None
        
        # Heuristically solve root node as MIP to get an initial upper bound
        mip_obj, mip_sol, mip_infeasible = self.solve_rmp_as_mip(root_tours)
        if not mip_infeasible and mip_obj < upper_bound:
            upper_bound = mip_obj
            best_solution_tours = root_tours
            best_primal_solution = mip_sol
            print(f"--- Initial Upper Bound from root node routes: {upper_bound:.2f} ---")


        node_queue = deque([(root_lb, root_tours.copy(), [], [])]) 
        
        print(f"\n--- Starting Branch and Bound (Root LB: {root_lb:.2f}) ---")
        node_count = 0
        while node_queue:
            node_count += 1
            parent_lb, parent_tours, separate_pairs, together_pairs = node_queue.popleft()
            
            if parent_lb >= upper_bound:
                print(f"\n--- Node {node_count}: Pruned pre-emptively (Parent LB {parent_lb:.2f} >= UB {upper_bound:.2f}) ---")
                continue

            print(f"\n--- Node {node_count}: (Parent LB: {parent_lb:.2f}, Current UB: {upper_bound:.2f}) Separating {len(separate_pairs)} pairs, Grouping {len(together_pairs)} pairs ---")
            
            tours, lower_bound, primal_sol, is_integral = self.column_generation(
                parent_tours.copy(), separate_pairs, together_pairs
            )
            
            if lower_bound is None or lower_bound >= upper_bound:
                reason = "Infeasible" if lower_bound is None else "LB >= UB"
                print(f"Node {node_count} pruned. (Reason: {reason}, LB={lower_bound}, UB={upper_bound:.2f})")
                continue

            print(f"Node {node_count}: Heuristically solving RMP as MIP to find UB...")
            mip_obj, mip_sol, mip_infeasible = self.solve_rmp_as_mip(tours)
            if not mip_infeasible and mip_obj < upper_bound:
                upper_bound = mip_obj
                best_solution_tours = tours
                best_primal_solution = mip_sol
                print(f"*** New best solution found! Upper Bound updated to: {upper_bound:.2f} ***")

            if lower_bound >= upper_bound:
                print(f"Node {node_count} pruned after UB update. (LB {lower_bound:.2f} >= UB {upper_bound:.2f})")
                continue

            if is_integral:
                print(f"Node {node_count}: Found an integral solution with cost {lower_bound:.2f}")
                if lower_bound < upper_bound:
                    upper_bound = lower_bound
                    best_solution_tours = tours
                    best_primal_solution = primal_sol
                    print(f"*** New best solution found! Upper Bound updated to: {upper_bound:.2f} ***")
                continue

            print(f"Node {node_count}: Fractional solution with LB {lower_bound:.2f}. Branching...")
            pair_to_branch_on = self.find_customer_pair_to_branch_on(tours, primal_sol, separate_pairs, together_pairs)
            
            if pair_to_branch_on is None:
                print(f"Node {node_count} pruned. Could not find a fractional pair to branch on.")
                continue
            
            print(f"Branching on customer pair: {pair_to_branch_on}")

            # BRANCH 1: Force customers to be SEPARATE
            new_separate_pairs = separate_pairs + [pair_to_branch_on]
            tours_for_separate_branch = {
                k: v for k, v in tours.items() 
                if not self._are_customers_in_tour(pair_to_branch_on, v['tour'])
            }
            node_queue.append((lower_bound, tours_for_separate_branch, new_separate_pairs, together_pairs))
            
            # BRANCH 2: Force customers to be TOGETHER
            new_together_pairs = together_pairs + [pair_to_branch_on]
            node_queue.append((lower_bound, tours.copy(), separate_pairs, new_together_pairs))

        print("\n--- Branch and Price Finished ---")
        if best_solution_tours:
            print(f"Optimal solution value: {round(upper_bound,2)}")
            print("Optimal routes:")
            if best_primal_solution is not None:
                route_list = list(best_solution_tours.values())
                # Adjust for cases where the number of routes and solution length might differ
                num_routes_in_sol = len(best_primal_solution)
                for i, val in enumerate(best_primal_solution):
                    if val > 0.99:
                        if i < len(route_list):
                            route_data = route_list[i]
                            print(f"  - Tour: {route_data['tour']}, Length: {route_data['length']:.2f}, Load: {route_data['load']:.2f}")
            else:
                print("Could not retrieve final solution details.")
        else:
            print("No integer solution found.")
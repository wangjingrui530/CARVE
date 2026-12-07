import argparse
import itertools
from pathlib import Path
import time
import warnings

import gurobipy as gp
from gurobipy import GRB
import networkx as nx


GUROBI_STATUS_NAMES = {
    getattr(GRB.Status, name): name for name in dir(GRB.Status) if name.isupper()
}


def solver_result(model, x_i, C, build_time, solve_time, include_status):
    """Read the incumbent, if available, and optionally append Gurobi's termination status."""
    attack_nodes = None
    model_lcc = None
    if model.SolCount > 0:
        attack_nodes = [node for node, var in x_i.items() if var.X > 0.5]
        model_lcc = C.X

    result = (attack_nodes, model_lcc, build_time, solve_time)
    if include_status:
        status = GUROBI_STATUS_NAMES.get(model.Status, f"STATUS_{model.Status}")
        return (*result, status)
    return result


def create_specific_network(net_name='USAir97.mtx'):
    graph = nx.Graph()

    path = Path(__file__).resolve().parent / "real_network" / net_name
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.lstrip().startswith(('%', '#')):
                continue
                
            parts = line.split()
            if len(parts) >= 2:
                left_node, right_node = parts[0], parts[1]
                if left_node == right_node:
                    graph.add_node(left_node)
                    continue
                graph.add_edge(left_node, right_node)
    return graph


def get_top_ci_nodes(graph, top_k, radius=2):
    """Return the top-ranked nodes under the radius-r collective influence score."""
    ci_scores = {}
    
    for node in graph.nodes():
        degree_n = graph.degree(node)
        if degree_n <= 1:
            ci_scores[node] = 0
            continue
            
        visited = {node}
        current_level = [node]
        for _ in range(radius):
            next_level = []
            for v in current_level:
                for neighbor in graph.neighbors(v):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_level.append(neighbor)
            current_level = next_level
            
        # CI_r(i) = (deg(i) - 1) sum_{j in boundary(i, r)} (deg(j) - 1).
        ci_sum = sum(graph.degree(boundary_node) - 1 for boundary_node in current_level)
        ci_scores[node] = (degree_n - 1) * ci_sum
        
    sorted_nodes = sorted(ci_scores.keys(), key=lambda n: ci_scores[n], reverse=True)
    return sorted_nodes[:top_k]


def tri_09(
    graph,
    attack_budget,
    time_limit=300,
    output_flag=1,
    *, include_status=False,
):
    """Solve MinMaxC using the Tri-09 formulation."""
    build_start_time = time.time()
    nodes = sorted(graph.nodes())

    pairs = [(i, j) for i in nodes for j in nodes if i < j]

    model = gp.Model()
    model.setParam("OutputFlag", output_flag)
    model.setParam("TimeLimit", time_limit)

    # x_i marks interdicted vertices; y_ij marks connectivity; C is the LCC size.
    x_i = model.addVars(nodes, vtype=GRB.BINARY)
    C = model.addVar(vtype=GRB.CONTINUOUS, lb=0.0)
    y_ij = model.addVars(pairs, vtype=GRB.BINARY)

    model.setObjective(C, GRB.MINIMIZE)

    model.addConstr(gp.quicksum(x_i[v] for v in nodes) <= attack_budget)

    # Interdicted vertices cannot be connected to any residual vertex.
    model.addConstrs((y_ij[i, j] <= 1 - x_i[i] for (i, j) in pairs))
    model.addConstrs((y_ij[i, j] <= 1 - x_i[j] for (i, j) in pairs))

    for (i, j) in graph.edges():
        model.addConstr(
            y_ij[min(i, j), max(i, j)] >= 1 - x_i[i] - x_i[j],
        )

    # The three inequalities enforce transitivity for every vertex triple.
    for (i, j, k) in itertools.combinations(nodes, 3):
        model.addConstr(y_ij[i, j] + y_ij[j, k] - y_ij[i, k] <= 1)
        model.addConstr(y_ij[i, j] - y_ij[j, k] + y_ij[i, k] <= 1)
        model.addConstr(-y_ij[i, j] + y_ij[j, k] + y_ij[i, k] <= 1)

    # Each surviving vertex induces a lower bound on the LCC size.
    for i in nodes:
        model.addConstr(
            C >= 1 - x_i[i] + gp.quicksum(
                y_ij[min(i, j), max(i, j)] for j in nodes if j != i
            ),
        )

    model.update()
    build_time = time.time() - build_start_time

    solve_start_time = time.time()
    model.optimize()
    solve_time = time.time() - solve_start_time

    return solver_result(model, x_i, C, build_time, solve_time, include_status)


def agg_14(
    graph,
    attack_budget,
    time_limit=300,
    output_flag=1,
    *, include_status=False,
):
    """Solve MinMaxC using the Agg-14 formulation."""
    build_start_time = time.time()
    nodes = sorted(graph.nodes())
    pairs = [(i, j) for i in nodes for j in nodes if i < j]
    
    model = gp.Model()
    model.setParam("OutputFlag", output_flag)
    model.setParam("TimeLimit", time_limit)

    # x_i marks interdicted vertices; y_ij marks connectivity; C is the LCC size.
    x_i = model.addVars(nodes, vtype=GRB.BINARY)

    C = model.addVar(vtype=GRB.CONTINUOUS)
    y_ij = model.addVars(pairs, vtype=GRB.BINARY)

    model.setObjective(C, GRB.MINIMIZE)

    model.addConstr(gp.quicksum(x_i[v] for v in nodes) <= attack_budget)
    
    for (i, j) in graph.edges():
        model.addConstr(y_ij[min(i, j), max(i, j)] >= 1 - x_i[i] - x_i[j])
            
    # Aggregated neighborhood constraints propagate residual connectivity.
    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            model.addConstr(
                y_ij[min(i, j), max(i, j)] >= gp.quicksum(
                    y_ij[min(k, j), max(k, j)]
                    for k in graph.neighbors(i)
                    if k != j
                ) / len(nodes) - x_i[i]
            )

    for i in nodes:
        model.addConstr(
            C >= gp.quicksum(
                y_ij[min(i, j), max(i, j)] for j in nodes if j != i
            ) + 1 - x_i[i]
        )


    model.update()
    build_time = time.time() - build_start_time

    solve_start_time = time.time()
    model.optimize()
    solve_time = time.time() - solve_start_time

    return solver_result(model, x_i, C, build_time, solve_time, include_status)


def carve(
    graph,
    attack_budget,
    maximal_cliques,
    ci_nodes,
    time_limit=300,
    output_flag=1,
    *, include_status=False,
):
    """Solve MinMaxC using the CARVE formulation and separation procedure."""
    build_start_time = time.time()
    nodes = list(graph.nodes())
    n = len(nodes)
    neighbors = {v: set(graph.neighbors(v)) for v in nodes}
    degree_one_nodes = {v for v in nodes if len(neighbors[v]) == 1}

    # Apply degree-one dominance and symmetry fixing.
    fixed_nodes = {
        v
        for v in degree_one_nodes
        if next(iter(neighbors[v])) not in degree_one_nodes
    }

    for component in nx.connected_components(graph):
        if len(component) == 2:
            fixed_nodes.add(max(component))

    if n < 3 or attack_budget >= n:
        fixed_nodes = set()

    degree_one_nodes = fixed_nodes

    pairs = [(i, j) for i in nodes for j in nodes if i < j]
    
    model = gp.Model()
    model.setParam("OutputFlag", output_flag)
    model.setParam("LazyConstraints", 1)
    model.setParam("TimeLimit", time_limit)
    model.setParam("MIPGapAbs", 0.999)
    
    # x_i marks interdicted vertices; y_ij relaxes connectivity; C is the LCC size.
    x_i = model.addVars(nodes, vtype=GRB.BINARY)
    for v in degree_one_nodes:
        model.addConstr(x_i[v] == 0)

    y_ij = model.addVars(pairs, lb=0, ub=1, vtype=GRB.CONTINUOUS)
    C = model.addVar(lb=0, vtype=GRB.CONTINUOUS)

    model.setObjective(C, GRB.MINIMIZE)

    model.addConstr(gp.quicksum(x_i[v] for v in nodes) <= attack_budget)

    for i in nodes:
        model.addConstr(
            C >= (1 - x_i[i]) + gp.quicksum(
                y_ij[min(i, j), max(i, j)] for j in nodes if j != i
            )
        )

    for left_node, right_node in graph.edges():
        model.addConstr(
            y_ij[min(left_node, right_node), max(left_node, right_node)]
            >= 1 - x_i[left_node] - x_i[right_node]
        )
    
    # Clique and hub inequalities strengthen the LCC lower bound.
    for c in maximal_cliques:
        model.addConstr(C >= gp.quicksum(1 - x_i[i] for i in c))

    positive_degree_nodes = [i for i in nodes if graph.degree(i) > 0]
    top_k = max(1, (len(positive_degree_nodes) + 4) // 5)

    hub_nodes = sorted(
        positive_degree_nodes,
        key=lambda i: graph.degree(i),
        reverse=True,
    )[:top_k]

    for i in hub_nodes:
        degree_i = graph.degree(i)
        model.addConstr(
            C >= (degree_i + 1) * (1 - x_i[i])
            - gp.quicksum(x_i[j] for j in graph.neighbors(i)),
        )

    def path_cut_callback(model, where):
        if where == GRB.Callback.MIPSOL:
            x_i_values = model.cbGetSolution(x_i)
            y_ij_values = model.cbGetSolution(y_ij)
            C_value = model.cbGetSolution(C)
            
            surviving_nodes = [v for v in nodes if x_i_values[v] < 0.5]
            survivor_graph = graph.subgraph(surviving_nodes)
            
            components = list(nx.connected_components(survivor_graph))
            if not components:
                return
                
            for comp in components:
                comp_size = len(comp)
                comp_list = list(comp)

                if comp_size <= C_value:
                    continue
                
                # Separate path cuts from a maximum-degree component root.
                root = max(comp_list, key=lambda n: survivor_graph.degree(n))
                
                paths = nx.single_source_shortest_path(survivor_graph, root)
                
                for j in comp_list:
                    if j == root:
                        continue
                        
                    y_key = (min(root, j), max(root, j))
                    
                    if y_ij_values[y_key] < 1:
                        path = paths[j]
                        model.cbLazy(
                            y_ij[y_key] >= 1 - gp.quicksum(x_i[v] for v in path)
                        )
                          
                        
        elif where == GRB.Callback.MIPNODE:
            if model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.OPTIMAL:
                node_cnt = model.cbGet(GRB.Callback.MIPNODE_NODCNT)

                # Run the CI-guided primal heuristic every 50 search nodes.
                if node_cnt > 0 and node_cnt % 50 == 0 and ci_nodes is not None:
                    x_i_relaxation = model.cbGetNodeRel(x_i)
                    
                    node_scores = {}
                    max_rank = len(ci_nodes)
                    for rank, v in enumerate(ci_nodes):
                        node_scores[v] = (
                            (max_rank - rank) / max_rank * 0.5
                            + x_i_relaxation[v] * 0.5
                        )
                        
                    heuristic_candidates = [v for v in nodes if v not in degree_one_nodes]
                    heuristic_attack = sorted(
                        heuristic_candidates,
                        key=lambda v: node_scores[v],
                        reverse=True,
                    )[:attack_budget]
                    heuristic_attack_set = set(heuristic_attack)
                    
                    surviving = [v for v in nodes if v not in heuristic_attack_set]
                    heuristic_survivor_graph = graph.subgraph(surviving)
                    C_heuristic = (
                        len(max(nx.connected_components(heuristic_survivor_graph), key=len))
                        if len(heuristic_survivor_graph) > 0
                        else 0
                    )
                    
                    current_best_C = model.cbGet(GRB.Callback.MIPNODE_OBJBST)
                    
                    # Submit only incumbents that improve the current bound.
                    if C_heuristic < current_best_C - 0.5:
                        for v in nodes:
                            model.cbSetSolution(
                                x_i[v],
                                1.0 if v in heuristic_attack_set else 0.0,
                            )
                        
                        model.cbSetSolution(C, C_heuristic)

                        for i in range(len(nodes)):
                            for j in range(i + 1, len(nodes)):
                                y_key = (min(nodes[i], nodes[j]), max(nodes[i], nodes[j]))
                                model.cbSetSolution(y_ij[y_key], 0.0)
                        
                        components = list(nx.connected_components(heuristic_survivor_graph))
                        for comp in components:
                            comp_list = list(comp)
                            for i in range(len(comp_list)):
                                for j in range(i + 1, len(comp_list)):
                                    left_node, right_node = comp_list[i], comp_list[j]
                                    y_key = (
                                        min(left_node, right_node),
                                        max(left_node, right_node),
                                    )
                                    model.cbSetSolution(y_ij[y_key], 1.0)
                        
                        model.cbUseSolution()
                        
    model.update()
    build_time = time.time() - build_start_time

    solve_start_time = time.time()
    model.optimize(path_cut_callback)
    solve_time = time.time() - solve_start_time

    return solver_result(model, x_i, C, build_time, solve_time, include_status)


def pav_lazy(
    graph,
    attack_budget,
    time_limit=300,
    output_flag=1,
    *, include_status=False,
):
    """Solve MinMaxC using the Pav-Lazy callback formulation."""
    build_start_time = time.time()
    nodes = sorted(graph.nodes())
    n = len(nodes)
    pairs = [(i, j) for i in nodes for j in nodes if i < j]

    if not 0 <= attack_budget <= n:
        raise ValueError("attack_budget must be between 0 and the number of nodes")

    # Self-loops are omitted because they do not affect residual connectivity.
    simple_graph = nx.Graph()
    simple_graph.add_nodes_from(nodes)
    for i, j in graph.edges():
        if i != j:
            simple_graph.add_edge(i, j)

    neighbors = {i: set(simple_graph.neighbors(i)) for i in nodes}

    # Precompute the essential neighborhoods N(i, j) used by the triangular constraints.
    essential_neighbors = {}
    for i in nodes:
        for j in nodes:
            if i != j:
                essential_neighbors[i, j] = []

        for k in neighbors[i]:
            removed = set(neighbors[i])
            removed.discard(k)
            removed.add(i)

            reachable = set()
            stack = [k]
            while stack:
                current = stack.pop()
                if current in reachable or current in removed:
                    continue
                reachable.add(current)
                for nxt in neighbors[current]:
                    if nxt not in reachable and nxt not in removed:
                        stack.append(nxt)

            for j in nodes:
                if j != i and j in reachable:
                    essential_neighbors[i, j].append(k)

    model = gp.Model("Pavlikov2018_MinLCC")
    model.setParam("OutputFlag", output_flag)
    model.setParam("TimeLimit", time_limit)

    # x_i marks interdicted vertices; y_ij relaxes connectivity; C is the LCC size.
    x_i = model.addVars(nodes, vtype=GRB.BINARY)
    y_ij = model.addVars(pairs, lb=0, ub=1, vtype=GRB.CONTINUOUS)
    C = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)

    def y_star(a, b):
        """Return y_ab, with self-connectivity represented by 1 - x_i[a]."""
        if a == b:
            return 1 - x_i[a]
        return y_ij[min(a, b), max(a, b)]


    model.setObjective(C, GRB.MINIMIZE)

    model.addConstr(gp.quicksum(x_i[i] for i in nodes) <= attack_budget)

    # Equation (3.7) connects adjacent surviving vertices.
    for i, j in pairs:
        if simple_graph.has_edge(i, j):
            model.addConstr(y_star(i, j) >= 1 - x_i[i] - x_i[j])

    # The epigraph inequalities bound C by every residual component size.
    for i in nodes:
        model.addConstr(
            C >= gp.quicksum(y_star(i, j) for j in nodes if j != i) + 1 - x_i[i]
        )

    # Use the same Equation (3.8) pool as Pav-L2, but separate it by callback.
    lazy_pool = []
    for i, j in pairs:
        if simple_graph.has_edge(i, j):
            continue

        left_neighbors = essential_neighbors[i, j]
        right_neighbors = essential_neighbors[j, i]

        use_left_side = len(left_neighbors) <= len(right_neighbors)
        if not left_neighbors and right_neighbors:
            use_left_side = False
        chosen_neighbors = left_neighbors if use_left_side else right_neighbors

        for k in chosen_neighbors:
            flag = "ik" if use_left_side else "jk"
            lazy_pool.append((i, j, k, flag))

    model.setParam("LazyConstraints", 1)

    def lazy_cut_callback(model, where):
        if where == GRB.Callback.MIPSOL:
            x_i_values = model.cbGetSolution(x_i)
            y_ij_values = model.cbGetSolution(y_ij)
            added = 0

            def y_value(a, b):
                if a == b:
                    return 1 - x_i_values[a]
                return y_ij_values[min(a, b), max(a, b)]

            for i, j, k, flag in lazy_pool:
                if flag == "ik":
                    if y_value(i, j) + 1e-6 < y_value(k, j) - x_i_values[i]:
                        model.cbLazy(y_star(i, j) >= y_star(k, j) - x_i[i])
                        added += 1
                else:
                    if y_value(i, j) + 1e-6 < y_value(i, k) - x_i_values[j]:
                        model.cbLazy(y_star(i, j) >= y_star(i, k) - x_i[j])
                        added += 1

                # Limit callback overhead while still rejecting the incumbent.
                if added >= 1000:
                    break

    model.update()
    build_time = time.time() - build_start_time

    solve_start_time = time.time()
    model.optimize(lazy_cut_callback)
    solve_time = time.time() - solve_start_time

    return solver_result(model, x_i, C, build_time, solve_time, include_status)


def pav_l2(
    graph,
    attack_budget,
    time_limit=300,
    output_flag=1,
    *, include_status=False,
):
    """Solve MinMaxC using the Pav-L2 (P2+lazy2) formulation."""
    build_start_time = time.time()
    nodes = sorted(graph.nodes())
    n = len(nodes)
    pairs = [(i, j) for i in nodes for j in nodes if i < j]

    if not 0 <= attack_budget <= n:
        raise ValueError("attack_budget must be between 0 and the number of nodes")

    # Self-loops are omitted because they do not affect residual connectivity.
    simple_graph = nx.Graph()
    simple_graph.add_nodes_from(nodes)
    for a, b in graph.edges():
        if a != b:
            simple_graph.add_edge(a, b)

    neighbors = {v: set(simple_graph.neighbors(v)) for v in nodes}

    model = gp.Model("Pavlikov2018_L2")
    model.setParam("OutputFlag", output_flag)
    model.setParam("TimeLimit", time_limit)

    # x_i marks interdicted vertices; y_ij relaxes connectivity; C is the LCC size.
    x_i = model.addVars(nodes, vtype=GRB.BINARY)

    y_ij = model.addVars(pairs, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS)

    C = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS)
    model.setObjective(C, GRB.MINIMIZE)

    model.addConstr(gp.quicksum(x_i[v] for v in nodes) <= attack_budget)

    def y_star(a, b):
        """Return y_ab*; self-connectivity is 1 - x_i[a]."""
        if a == b:
            return 1 - x_i[a]
        return y_ij[min(a, b), max(a, b)]

    # Precompute the essential neighborhoods N(i, j) from Equations (3.1)--(3.2).
    essential_neighbors = {}
    for i in nodes:
        for j in nodes:
            if i != j:
                essential_neighbors[i, j] = []

        for k in neighbors[i]:
            removed = set(neighbors[i])
            removed.discard(k)
            removed.add(i)

            reachable = set()
            stack = [k]
            while stack:
                current = stack.pop()
                if current in reachable or current in removed:
                    continue
                reachable.add(current)
                for nxt in neighbors[current]:
                    if nxt not in reachable and nxt not in removed:
                        stack.append(nxt)

            for j in nodes:
                if j != i and j in reachable:
                    essential_neighbors[i, j].append(k)

    # Equations (3.3) and (3.7) connect adjacent surviving vertices.
    for i, j in pairs:
        if simple_graph.has_edge(i, j):
            model.addConstr(
                y_star(i, j) >= 1 - x_i[i] - x_i[j],
            )

    # Mark the essential triangular constraints in Equation (3.8) as Lazy=2.
    for i, j in pairs:
        if simple_graph.has_edge(i, j):
            continue

        left_neighbors = essential_neighbors[i, j]
        right_neighbors = essential_neighbors[j, i]

        # Use the nonempty side with fewer essential neighbors.
        use_left_side = len(left_neighbors) <= len(right_neighbors)
        if not left_neighbors and right_neighbors:
            use_left_side = False
        chosen_neighbors = left_neighbors if use_left_side else right_neighbors

        if not chosen_neighbors:
            continue

        for k in chosen_neighbors:
            if use_left_side:
                triangular_constraint = model.addConstr(
                    y_star(i, j) >= y_star(k, j) - x_i[i],
                )
            else:
                triangular_constraint = model.addConstr(
                    y_star(i, j) >= y_star(i, k) - x_i[j],
                )
            triangular_constraint.Lazy = 2

    # Equation (4.2) defines the F2 epigraph for the LCC objective.
    for i in nodes:
        model.addConstr(
            C >= gp.quicksum(y_star(i, j) for j in nodes if j != i) + 1 - x_i[i],
        )

    model.update()
    build_time = time.time() - build_start_time

    solve_start_time = time.time()
    model.optimize()
    solve_time = time.time() - solve_start_time

    return solver_result(model, x_i, C, build_time, solve_time, include_status)


def run_pure_benchmark(
    method_name="CARVE", network_group="real", time_limit=3600, output_flag=0,
    *, instance=None, budget=None,
):
    if instance is not None:
        path = Path(instance).resolve()
        graph = create_specific_network(path)
        if budget is None or not 0 <= budget <= len(graph):
            raise ValueError(f"--budget must be between 0 and {len(graph)} for {path.name}")
        network_cases = [(path.stem, graph, budget)]
    elif network_group == "real":
        # Real-network instances and attack budgets reported in the paper.
        network_cases = [
            ("Chesapeake", create_specific_network("road-chesapeake.mtx"), 5),
            ("US-states-net", create_specific_network("contiguous-usa.txt"), 5),
            ("bfwb62", create_specific_network("bfwb62.mtx"), 10),
            ("911-terrorists", create_specific_network("911-weighted.txt"), 10),
            ("Dolphins", create_specific_network("soc-dolphins.mtx"), 10),
            ("ENZYMES-118", create_specific_network("ENZYMES_g118.edges"), 10),
            ("Twitter-retweet", create_specific_network("rt-retweet.mtx"), 10),
            ("IEEE-118-bus", create_specific_network("ieee118bus.mtx"), 10),
        ]
    elif network_group == "generated":
        generated_networks = [
            ("Barabasi-Albert", nx.barabasi_albert_graph(14, 2, seed=5)),
            ("Watts-Strogatz", nx.watts_strogatz_graph(14, 4, 0.2, seed=5)),
            ("Erdos-Renyi", nx.erdos_renyi_graph(14, 0.25, seed=5)),
        ]
        attack_budgets = [1, 2]
        network_cases = [
            (network_name, graph, attack_budget)
            for network_name, graph in generated_networks
            for attack_budget in attack_budgets
        ]
    else:
        raise ValueError(f"Unknown network_group: {network_group}")

    total_time = 0

    print(
        f"{'Network':<16} | {'Method':<8} | {'Nodes':<5} | {'Edges':<5} | "
        f"{'Budget':<6} | {'Build (s)':<9} | {'Solve (s)':<9} | "
        f"{'Model LCC':<9} | {'Verified LCC':<12} | {'Status'}"
    )
    print("-" * 125)

    for network_name, graph, attack_budget in network_cases:
        graph = nx.convert_node_labels_to_integers(graph, first_label=1)

        # Report graph statistics and CARVE preprocessing as part of build time.
        preprocessing_start_time = time.time()
        edges_count = graph.number_of_edges()
        maximal_cliques = None
        ci_nodes = None

        if method_name == "CARVE":
            maximal_cliques = list(nx.find_cliques(graph))
            maximal_cliques.sort(key=len, reverse=True)
            ci_nodes = get_top_ci_nodes(graph, top_k=graph.number_of_nodes())

        preprocessing_time = time.time() - preprocessing_start_time

        if method_name == "CARVE":
            result = carve(
                graph,
                attack_budget,
                maximal_cliques,
                ci_nodes,
                time_limit=time_limit,
                output_flag=output_flag,
                include_status=True,
            )
        elif method_name == "Pav-L2":
            result = pav_l2(
                graph,
                attack_budget,
                time_limit=time_limit,
                output_flag=output_flag,
                include_status=True,
            )
        elif method_name == "Pav-Lazy":
            result = pav_lazy(
                graph,
                attack_budget,
                time_limit=time_limit,
                output_flag=output_flag,
                include_status=True,
            )
        elif method_name == "Agg-14":
            result = agg_14(
                graph,
                attack_budget,
                time_limit=time_limit,
                output_flag=output_flag,
                include_status=True,
            )
        elif method_name == "Tri-09":
            result = tri_09(
                graph,
                attack_budget,
                time_limit=time_limit,
                output_flag=output_flag,
                include_status=True,
            )
        else:
            raise ValueError(f"Unknown method_name: {method_name}")

        attack_nodes, model_lcc_size, build_time, solve_time, status = result
        build_time += preprocessing_time
        total_time += build_time + solve_time

        if attack_nodes is None:
            verified_lcc_size = None
        else:
            survivor_graph = graph.subgraph(set(graph.nodes()) - set(attack_nodes))
            verified_lcc_size = max(
                (len(component) for component in nx.connected_components(survivor_graph)),
                default=0,
            )
            if len(attack_nodes) > attack_budget:
                warnings.warn(f"{network_name} ({method_name}): removal set exceeds the budget.")
            if verified_lcc_size != round(model_lcc_size):
                warnings.warn(
                    f"{network_name} ({method_name}): model LCC is {model_lcc_size:g}, "
                    f"recomputed LCC is {verified_lcc_size}."
                )

        model_lcc_text = "-" if model_lcc_size is None else f"{model_lcc_size:.2f}"
        verified_lcc_text = "-" if verified_lcc_size is None else str(verified_lcc_size)

        print(
            f"{network_name:<16} | {method_name:<8} | "
            f"{graph.number_of_nodes():<5} | {edges_count:<5} | {attack_budget:<6} | "
            f"{build_time:<9.4f} | {solve_time:<9.4f} | "
            f"{model_lcc_text:<9} | {verified_lcc_text:<12} | {status}"
        )

    print(f"\nTotal time for all cases: {total_time:.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description="Solve the MinMaxC network dismantling problem.")
    parser.add_argument("--method", choices=("CARVE", "Pav-L2", "Pav-Lazy", "Agg-14", "Tri-09"),
                        default="CARVE", help="Solver to run (default: CARVE).")
    parser.add_argument("--network-group", choices=("real", "generated"),
                        help="Run a benchmark group with its preset budgets (default: real).")
    parser.add_argument("--instance", type=Path, metavar="FILE",
                        help="Run one edge-list file with --budget. Use without --network-group.")
    parser.add_argument("--budget", type=int, metavar="B", help="Node-removal budget for --instance.")
    parser.add_argument("--time-limit", type=int, default=3600, metavar="SECONDS",
                        help="Gurobi solve time limit per instance and budget (default: 3600).")
    parser.add_argument("--solver-log", action="store_true", help="Show the Gurobi solver log.")
    args = parser.parse_args()
    if args.network_group is not None and args.instance is not None:
        parser.error("choose either --network-group or --instance")
    if args.instance is not None and args.budget is None:
        parser.error("--instance requires --budget")
    if args.budget is not None and args.instance is None:
        parser.error("--budget requires --instance")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")

    if args.network_group is None:
        args.network_group = "real"

    try:
        run_pure_benchmark(
            method_name=args.method, network_group=args.network_group, time_limit=args.time_limit,
            output_flag=int(args.solver_log), instance=args.instance, budget=args.budget,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

# CARVE: An Efficient Exact Solver for Network Dismantling

CARVE is an exact branch-and-cut solver for MinMaxC. Given an undirected graph and a removal budget $b$, it finds up to $b$ nodes whose removal minimizes the size of the largest remaining connected component (LCC).

## Run CARVE

Install the Python dependencies and use a Gurobi license that supports the model size.

```bash
python -m pip install networkx gurobipy
```

From the repository root, run CARVE on the eight default real networks with their preset removal budgets.

```bash
python network_disintergration.py
```

To select one of the 25 instances in [real_network/](real_network/), pass its file path and a removal budget.

```bash
python network_disintergration.py --instance real_network/road-chesapeake.mtx --budget 5
```

Use `--method` to select `CARVE` (default), `Pav-L2`, `Pav-Lazy`, `Agg-14`, or `Tri-09`. The default solve time limit is 3,600 seconds per case. Use `--time-limit SECONDS` to change it or `--help` to see all options.

## Example output

The Chesapeake command above produces one row. Timings vary by machine and run.

| Network | Method | Nodes | Edges | Budget | Build (s) | Solve (s) | Model LCC | Verified LCC | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| road-chesapeake | CARVE | 39 | 170 | 5 | 0.0070 | 0.1105 | 30.00 | 30 | OPTIMAL |

On this 39-node, 170-edge network, the minimum LCC size after removing up to 5 nodes is 30. Gurobi reported an objective of 30.00 (`Model LCC`) and terminated with `OPTIMAL` status. Removing the returned nodes and recomputing the largest component independently gave 30 (`Verified LCC`).

`Build (s)` includes preprocessing and model construction. `Solve (s)` measures time spent in Gurobi. The final line, `Total time for all cases: 0.12 seconds`, sums both times across all rows.

`Status` reports Gurobi's termination status. If the run reaches its time limit, the row shows `TIME_LIMIT`. The two LCC columns then describe the best solution found so far, or show `-` if Gurobi found no feasible solution.

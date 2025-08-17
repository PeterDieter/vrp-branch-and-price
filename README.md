# Branch and Price for the Capacitated Vehicle Routing Problem (CVRP)

This repository contains a Python implementation of a **Branch and Price** algorithm to solve the Capacitated Vehicle Routing Problem (CVRP). Branch and Price is a powerful optimization technique that combines the strengths of **column generation** (solving the linear programming relaxation efficiently) with a **branch and bound** framework to find the optimal integer solution.

The primary goal is to find a set of vehicle routes starting and ending at a central depot that serve all customers, respect vehicle capacity constraints, and minimize the total travel distance.

---

## Explanation
The pricing problem is solved as a MIP, where subtours are lazily added. In the future, dynamic programming could be used to solve it. I branch upon customer pairs that are either forbidden or enforced, when solving the pricing problem. Also, after no improving route exists, the RMP is solved as a MIP, to quickly provide upper bounds and further reduce the Branch and Bound tree.

---

## Key Components

- `BranchAndPrice` Class (`solver.py`): The core of the solver.
- `main.py`: A simple script to demonstrate how to use the `BranchAndPrice` class.

---

## Dependencies

To run this code, you need the `highspy` library, which is a Python wrapper for the HiGHS linear programming solver, and `numpy` for numerical operations.

You can install them using pip:

```bash
pip install highspy numpy
```

and run the following to execute the code:

```bash
python main.py
```

# Master's Coursework at UNICAMP

Coursework from the M.Sc. in Computer Science at the University of Campinas (UNICAMP), covering two graduate courses:

- Introduction to Artificial Intelligence (MO416)
- Topics in Combinatorial Optimization (MO824)

## Repository structure

| Directory | Contents |
| --- | --- |
| `Artificial-Intelligence/activity_1/` | Graph search in Python: Best-First Search, Iterative Deepening, A*, and IDA*, with input parsing and geometric helper functions. The same project is also published in [artificial-intelligence-unicamp](https://github.com/fernandesitalo/artificial-intelligence-unicamp). |
| `Combinatorial-Optimization/activity_1/` | Linear programming model in Python with Gurobi for a production and transportation planning problem: deciding how much of each product to produce at each factory and machine, and how much to ship from each factory to each customer, minimizing total cost. Includes an instance generator, instances with 100 to 1000 customers, a batch script (`run_run.sh`), solver outputs, and the assignment statement (PDF, in Portuguese). The same project is also published in [pesquisa-operacional-unicamp](https://github.com/fernandesitalo/pesquisa-operacional-unicamp). |
| `Combinatorial-Optimization/activity_2/` | Integer programming model in Python with Gurobi, using lazy constraints, for the k-similar traveling salesman problem (kSTSP): finding two Hamiltonian cycles of minimum total cost that share at least k edges. Includes the assignment statement (PDF, in Portuguese) and solver outputs. |
| `Combinatorial-Optimization/activity_3/` | Lagrangian relaxation approach (`ktsp_lagragian_relaxation.py`) in Python with Gurobi, with solver outputs. |
| `Combinatorial-Optimization/activity_4/` | GRASP (greedy randomized adaptive search procedure). `GRASP-Framework/` contains a Java GRASP framework applied to the quadratic binary function (QBF) problem, and `python/` contains a Python GRASP implementation with instances of the knapsack quadratic binary function (KQBF) problem. |

## Languages and tools

- Python
- Java
- Gurobi (Python API)
- Shell scripts for batch runs

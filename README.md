# Maze Solver Comparison Framework

A comprehensive framework for generating mazes and comparing the performance of various search and MDP algorithms.

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- Dependencies: `numpy`, `matplotlib`, `pandas`, `seaborn`

Install them via pip:

```bash
pip install numpy matplotlib pandas seaborn
```

### Running the Application

1. **Interactive GUI (Recommended)**

   ```bash
   python maze_gui.py
   ```

   - Select maze size and seed.
   - Choose algorithms to compare.
   - Watch real-time generation and solving animations.

2. **Command Line Interface**

   ```bash
   python main.py --width 20 --height 20 --algo astar_manhattan --visualize
   ```

   _Available Algorithms_: `dfs`, `bfs`, `astar_manhattan`, `astar_euclidean`, `gbfs`, `ucs`, `value_iteration`, `policy_iteration`.

3. **Benchmarking & Analysis**
   - **Run Benchmarks**: `python scripts/benchmark.py`
   - **Comprehensive Study**: `python scripts/comprehensive_analysis.py`

---

## 📊 Algorithms Overview

### Generation

- Recursive Backtracker
- Binary Tree
- Sidewinder

### Solving

- **Uninformed Search**: DFS, BFS, UCS
- **Informed Search**: A\* (Manhattan/Euclidean), GBFS
- **MDP (Reinforcement Learning)**: Value Iteration, Policy Iteration

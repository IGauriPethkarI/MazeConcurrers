import sys
import os
# Add the project root to sys.path to allow imports from 'core'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv
from core import solvers
from core.maze_generator import MazeGenerator
import time
import argparse

def run_benchmarks(sizes=[5, 10, 20, 30], instances=3, seed=None):
    results = []
    # Results directory is relative to project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "results")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for size in sizes:
        for i in range(instances):
            current_seed = seed + i if seed is not None else None
            print(f"Benchmarking size {size}x{size} (Instance {i+1}/{instances}, Seed: {current_seed})...")
            
            gen = MazeGenerator(size, size, seed=current_seed)
            maze = gen.generate()
            start = gen.start_pos
            goal = gen.goal_pos
            
            algorithms = [
                ("DFS", "Search", "Nodes", solvers.dfs, []),
                ("BFS", "Search", "Nodes", solvers.bfs, []),
                ("A*_Manhattan", "Search", "Nodes", solvers.a_star, [solvers.manhattan_distance, 1.0, 1.0]),
                ("A*_Euclidean", "Search", "Nodes", solvers.a_star, [solvers.euclidean_distance, 1.0, 1.0]),
                ("GBFS", "Search", "Nodes", solvers.a_star, [solvers.manhattan_distance, 0.0, 1.0]),
                ("UCS", "Search", "Nodes", solvers.a_star, [None, 1.0, 0.0]),
                ("Value_Iteration", "MDP", "Iterations", solvers.value_iteration, []),
                ("Policy_Iteration", "MDP", "Iterations", solvers.policy_iteration, [])
            ]
            
            for name, cat, metric_type, func, params in algorithms:
                res = func(maze, start, goal, *params)
                path_len = res["steps"] if res["path"] else -1
                
                results.append([
                    name, cat, metric_type, size, i, 
                    path_len, res["nodes"], res["time"], res["memory"]
                ])

    # Save results
    output_path = os.path.join(output_dir, "results.csv")
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Category", "MetricType", "Size", "Instance", "PathLength", "EffortValue", "TimeSeconds", "MemoryBytes"])
        writer.writerows(results)
    
    print(f"Benchmarks completed. Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 30], help="Maze sizes to benchmark")
    parser.add_argument("--instances", type=int, default=3, help="Number of instances per size")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility")
    args = parser.parse_args()
    
    run_benchmarks(args.sizes, args.instances, args.seed)

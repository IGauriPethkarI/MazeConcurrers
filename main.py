import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from core.maze_generator import MazeGenerator
from core import solvers

def main():
    parser = argparse.ArgumentParser(description="Maze Generator and Solver Comparison")
    parser.add_argument("--width", type=int, default=10, help="Width of the maze (number of cells)")
    parser.add_argument("--height", type=int, default=10, help="Height of the maze (number of cells)")
    parser.add_argument("--algo", type=str, default="all", 
                        choices=["dfs", "bfs", "astar_manhattan", "astar_euclidean", "gbfs", "ucs", "value_iteration", "policy_iteration", "all"],
                        help="Algorithm to run")
    parser.add_argument("--visualize", action="store_true", help="Visualize the maze and path")
    parser.add_argument("--gamma", type=float, default=0.9, help="Discount factor for MDP solvers")
    parser.add_argument("--epsilon", type=float, default=0.01, help="Convergence threshold for Value Iteration")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")

    args = parser.parse_args()

    # 1. Generate Maze
    print(f"Generating {args.width}x{args.height} maze (Seed: {args.seed})...")
    gen = MazeGenerator(args.width, args.height, seed=args.seed)
    maze = gen.generate()
    start = (1, 0)
    end = (2 * args.height - 1, 2 * args.width)

    algorithms = {
        "dfs": (solvers.dfs, []),
        "bfs": (solvers.bfs, []),
        "astar_manhattan": (solvers.a_star, [solvers.manhattan_distance, 1.0, 1.0]),
        "astar_euclidean": (solvers.a_star, [solvers.euclidean_distance, 1.0, 1.0]),
        "gbfs": (solvers.a_star, [solvers.manhattan_distance, 0.0, 1.0]),
        "ucs": (solvers.a_star, [None, 1.0, 0.0]),
        "value_iteration": (solvers.value_iteration, [args.gamma, args.epsilon]),
        "policy_iteration": (solvers.policy_iteration, [args.gamma])
    }

    if args.algo == "all":
        to_run = list(algorithms.keys())
    else:
        to_run = [args.algo]

    results = {}
    for algo_name in to_run:
        func, params = algorithms[algo_name]
        print(f"Running {algo_name}...")
        res = func(maze, start, end, *params)
        results[algo_name] = res
        print(f"  Result: Path Length={res['steps']}, Effort={res['nodes']}, Time={res['time']:.4f}s, Memory={res['memory']/1024:.2f}KB")

    if args.visualize:
        # Simple visualization of the last run path
        plt.figure(figsize=(10, 10))
        plt.imshow(maze, cmap='binary')
        if args.algo != "all" or len(to_run) == 1:
            res = results[to_run[0]]
            path = res['path']
            if path:
                py, px = zip(*path)
                plt.plot(px, py, color='red', linewidth=2)
        plt.title(f"Maze {args.width}x{args.height} - {args.algo}")
        plt.xticks([])
        plt.yticks([])
        plt.show()

if __name__ == "__main__":
    main()

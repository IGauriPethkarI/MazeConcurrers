import os
import sys
import csv
import time
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Add parent directory to path to import core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.maze_generator import MazeGenerator
from core.solvers import (
    bfs, dfs, a_star, 
    value_iteration, policy_iteration,
    manhattan_distance, euclidean_distance
)

def run_comprehensive_study():
    sizes = [10, 30, 50, 100]
    generators = ["backtracker", "binary_tree", "sidewinder"]
    solvers_list = [
        ("BFS", bfs, [], "Search"),
        ("DFS", dfs, [], "Search"),
        ("UCS", a_star, [None, 1.0, 0.0], "Search"),       # UCS: g-only, no heuristic
        ("GBFS", a_star, [manhattan_distance, 0.0, 1.0], "Search"),  # GBFS: h-only
        ("A* (Manhattan)", a_star, [manhattan_distance], "Search"),
        ("A* (Euclidean)", a_star, [euclidean_distance], "Search"),
        ("Value Iteration", value_iteration, [], "MDP"),
        ("Policy Iteration", policy_iteration, [], "MDP"),
    ]
    
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "study")
    img_dir = os.path.join(results_dir, "images")
    plot_dir = os.path.join(results_dir, "plots")
    
    for d in [results_dir, img_dir, plot_dir]:
        if not os.path.exists(d):
            os.makedirs(d)
    
    data = []
    
    for size in sizes:
        for gen_type in generators:
            print(f"Generating {size}x{size} maze using {gen_type}...")
            mg = MazeGenerator(size, size, seed=42)
            grid = mg.generate(method=gen_type)
            
            # Save initial maze
            init_img = os.path.join(img_dir, f"init_{size}_{gen_type}.png")
            if not os.path.exists(init_img):
                mg.visualize(filename=init_img)
            
            for solver_name, solver_func, args, category in solvers_list:
                # SKIP MDP for sizes > 30 to avoid long wait times as requested
                if category == "MDP" and size > 30:
                    print(f"  Skipping {solver_name} for size {size} (takes too long)")
                    continue
                    
                print(f"  Solving with {solver_name}...")
                
                try:
                    res = solver_func(grid, mg.start_pos, mg.goal_pos, *args)
                    
                    # Capture visualization for 30x30 as representative case
                    if size == 30:
                        solved_img = os.path.join(img_dir, f"solved_{size}_{gen_type}_{solver_name.replace('*', 'star').replace(' ', '_')}.png")
                        mg.visualize(filename=solved_img, path=res['path'], explored=res.get('explored'))
                    
                    data.append({
                        "Size": size,
                        "Generator": gen_type,
                        "Solver": solver_name,
                        "Category": category,
                        "Solved": res.get('solved', len(res['path']) > 0),
                        "Path Length": res['steps'],
                        "Nodes": res['nodes'],
                        "Time": res['time'],
                        "Memory": res['memory']
                    })
                except Exception as e:
                    print(f"Error running {solver_name} on {size}x{size}: {e}")

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(results_dir, "study_results.csv"), index=False)
    
    # --- Generate Granular Deep Analysis Charts ---
    print("Generating final deep analysis charts...")
    sns.set_theme(style="whitegrid")
    
    # Pre-process: Group by Size and Solver (Average over Generators)
    avg_df = df.groupby(["Size", "Solver", "Category"]).mean(numeric_only=True).reset_index()
    
    # ------- SEARCH PLOTS -------
    
    # 1. Search Solver Performance vs Size (BFS, DFS, A* Manhattan, A* Euclidean)
    plt.figure(figsize=(10, 6))
    search_only = avg_df[avg_df["Category"] == "Search"]
    sns.lineplot(data=search_only, x="Size", y="Time", hue="Solver", marker='o')
    plt.yscale('log')
    plt.title("Search Algorithm: Time vs Maze Size (Avg across Generators)")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "search_performance_with_euclidean.png"))
    plt.close()
    
    # 2. Search: Nodes Explored vs Size
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=search_only, x="Size", y="Nodes", hue="Solver", marker='s')
    plt.title("Search Algorithm: Nodes Explored vs Maze Size")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Nodes Explored")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "search_nodes_vs_size.png"))
    plt.close()
    
    # 3. Search: Memory vs Size
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=search_only, x="Size", y="Memory", hue="Solver", marker='^')
    plt.title("Search Algorithm: Memory Usage vs Maze Size")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Memory (Bytes)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "search_memory_vs_size.png"))
    plt.close()
    
    # ------- MDP PLOTS (sizes 10 and 30 only) -------
    
    mdp_only = avg_df[avg_df["Category"] == "MDP"]
    
    # 4. MDP: Time vs Size (10 and 30)
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=mdp_only, x="Size", y="Time", hue="Solver", marker='o')
    plt.title("MDP Algorithms: Time vs Maze Size (up to 30x30)")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "mdp_time_vs_size.png"))
    plt.close()
    
    # 5. MDP: Nodes/Iterations vs Size
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=mdp_only, x="Size", y="Nodes", hue="Solver", marker='s')
    plt.title("MDP Algorithms: Iterations vs Maze Size (up to 30x30)")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Iterations")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "mdp_effort_vs_size.png"))
    plt.close()
    
    # 6. MDP: Memory vs Size
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=mdp_only, x="Size", y="Memory", hue="Solver", marker='^')
    plt.title("MDP Algorithms: Memory Usage vs Maze Size (up to 30x30)")
    plt.xlabel("Maze Size")
    plt.ylabel("Avg Memory (Bytes)")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "mdp_memory_vs_size.png"))
    plt.close()
    
    # ------- COMBINED PLOTS -------
    
    # 7. All Algorithms at 30x30 — Time bar (Search + MDP together)
    plt.figure(figsize=(14, 6))
    df_30_avg = df[df["Size"] == 30].groupby(["Solver", "Category"]).mean(numeric_only=True).reset_index()
    solver_order = ["BFS", "DFS", "UCS", "GBFS", "A* (Manhattan)", "A* (Euclidean)", "Value Iteration", "Policy Iteration"]
    # Only include solvers that actually exist in data
    solver_order = [s for s in solver_order if s in df_30_avg["Solver"].values]
    sns.barplot(data=df_30_avg, x="Solver", y="Time", hue="Category", order=solver_order)
    plt.yscale('log')
    plt.title("All Algorithms: Time Comparison on 30x30 Maze (Search vs MDP)")
    plt.xlabel("Solver")
    plt.ylabel("Avg Time (s) - Log Scale")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "all_algorithms_time_30.png"))
    plt.close()
    
    # 7b. Search-Only Algorithms at 30x30 — head-to-head bar (includes GBFS & UCS)
    search_order = [s for s in ["BFS", "DFS", "UCS", "GBFS", "A* (Manhattan)", "A* (Euclidean)"] if s in df_30_avg["Solver"].values]
    df_30_search = df_30_avg[df_30_avg["Category"] == "Search"]
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Graph Search Algorithms: Head-to-Head at 30x30 (BFS vs DFS vs UCS vs GBFS vs A*)", fontsize=13, fontweight='bold')
    
    sns.barplot(data=df_30_search, x="Solver", y="Time", order=search_order, ax=axes[0], palette="Set2")
    axes[0].set_yscale('log'); axes[0].set_title("Execution Time (s)")
    axes[0].set_xticklabels(search_order, rotation=30, ha='right')
    
    sns.barplot(data=df_30_search, x="Solver", y="Nodes", order=search_order, ax=axes[1], palette="Set2")
    axes[1].set_title("Nodes Expanded"); axes[1].set_xticklabels(search_order, rotation=30, ha='right')
    
    sns.barplot(data=df_30_search, x="Solver", y="Memory", order=search_order, ax=axes[2], palette="Set2")
    axes[2].set_title("Memory (Bytes)"); axes[2].set_xticklabels(search_order, rotation=30, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "search_headtohead_30.png"))
    plt.close()
    
    # 8. All Algorithms at 30x30 — Effort/Nodes bar
    plt.figure(figsize=(14, 6))
    sns.barplot(data=df_30_avg, x="Solver", y="Nodes", hue="Category", order=solver_order)
    plt.title("All Algorithms: Effort Comparison on 30x30 Maze (Search vs MDP)")
    plt.xlabel("Solver")
    plt.ylabel("Avg Nodes / Iterations")
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "all_algorithms_effort_30.png"))
    plt.close()
    
    # 8b. Search: All 6 search algos performance vs size (line plots)
    search_full = avg_df[avg_df["Category"] == "Search"]
    search_line_order = ["BFS", "DFS", "UCS", "GBFS", "A* (Manhattan)", "A* (Euclidean)"]
    palette = {"BFS": "#3498db", "DFS": "#e74c3c", "UCS": "#9b59b6", "GBFS": "#f39c12",
               "A* (Manhattan)": "#1abc9c", "A* (Euclidean)": "#2ecc71"}
    
    # Time vs Size
    plt.figure(figsize=(11, 6))
    for s in search_line_order:
        d = search_full[search_full["Solver"] == s]
        if not d.empty:
            plt.plot(d["Size"], d["Time"], marker='o', label=s, color=palette.get(s))
    plt.yscale('log'); plt.title("All Graph Search Algorithms: Time vs Maze Size")
    plt.xlabel("Maze Size"); plt.ylabel("Avg Time (s) - Log Scale")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "all_search_time_vs_size.png"))
    plt.close()
    
    # Nodes vs Size
    plt.figure(figsize=(11, 6))
    for s in search_line_order:
        d = search_full[search_full["Solver"] == s]
        if not d.empty:
            plt.plot(d["Size"], d["Nodes"], marker='s', label=s, color=palette.get(s))
    plt.title("All Graph Search Algorithms: Nodes Explored vs Maze Size")
    plt.xlabel("Maze Size"); plt.ylabel("Avg Nodes Expanded")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "all_search_nodes_vs_size.png"))
    plt.close()
    
    # Memory vs Size
    plt.figure(figsize=(11, 6))
    for s in search_line_order:
        d = search_full[search_full["Solver"] == s]
        if not d.empty:
            plt.plot(d["Size"], d["Memory"], marker='^', label=s, color=palette.get(s))
    plt.title("All Graph Search Algorithms: Memory vs Maze Size")
    plt.xlabel("Maze Size"); plt.ylabel("Avg Memory (Bytes)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "all_search_memory_vs_size.png"))
    plt.close()
    
    # 9. Faceted Plot: Time Performance (Search vs MDP side-by-side)
    g = sns.FacetGrid(avg_df, col="Category", sharex=False, sharey=False, height=5, aspect=1.2)
    g.map_dataframe(sns.lineplot, x="Size", y="Time", hue="Solver", marker='o')
    g.add_legend()
    g.set_axis_labels("Maze Size", "Avg Execution Time (s)")
    for ax in g.axes.flatten(): ax.set_yscale('log')
    g.figure.suptitle("Execution Time: Search (all sizes) vs MDP (sizes 10 & 30)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "deep_analysis_time_faceted.png"))
    plt.close()
    
    # 10. Faceted Plot: Memory
    g = sns.FacetGrid(avg_df, col="Category", sharex=False, sharey=False, height=5, aspect=1.2)
    g.map_dataframe(sns.lineplot, x="Size", y="Memory", hue="Solver", marker='s')
    g.add_legend()
    g.set_axis_labels("Maze Size", "Avg Memory (Bytes)")
    g.figure.suptitle("Memory Usage: Search (all sizes) vs MDP (sizes 10 & 30)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "deep_analysis_memory_faceted.png"))
    plt.close()
    
    # 11. Faceted Plot: Effort
    g = sns.FacetGrid(avg_df, col="Category", sharex=False, sharey=False, height=5, aspect=1.2)
    g.map_dataframe(sns.lineplot, x="Size", y="Nodes", hue="Solver", marker='^')
    g.add_legend()
    g.set_axis_labels("Maze Size", "Avg Effort (Nodes/Itr)")
    g.figure.suptitle("Computational Effort: Search (all sizes) vs MDP (sizes 10 & 30)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "deep_analysis_effort_faceted.png"))
    plt.close()
    
    # 12. Master Efficiency: Time vs Nodes on 30x30 (all algorithms)
    fig, ax1 = plt.subplots(figsize=(14, 6))
    bars = sns.barplot(data=df_30_avg, x="Solver", y="Time", hue="Category", order=solver_order, ax=ax1, alpha=0.7)
    ax1.set_yscale('log')
    ax1.set_ylabel("Execution Time (s) - Log Scale")
    ax1.set_xlabel("")
    ax2 = ax1.twinx()
    x_positions = range(len(solver_order))
    nodes_vals = [df_30_avg[df_30_avg["Solver"] == s]["Nodes"].mean() for s in solver_order]
    ax2.plot(x_positions, nodes_vals, color='red', marker='D', linewidth=2, label="Nodes/Itr")
    ax2.set_ylabel("Nodes / Iterations")
    plt.title("Master Efficiency: Time vs Effort (30x30 Maze - All Algorithms)")
    plt.xticks(ticks=x_positions, labels=solver_order, rotation=30, ha='right')
    fig.legend(loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "master_efficiency_comparison.png"))
    plt.close()

    print(f"All plots generated. Study complete. Data saved in {results_dir}")

if __name__ == "__main__":
    run_comprehensive_study()

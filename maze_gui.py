import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import time
from core.maze_generator import MazeGenerator
from core import solvers
import threading
import matplotlib.cm as cm
import datetime

class MazeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Maze Game & Analysis")
        self.root.geometry("1300x950")
        self.root.configure(bg="#f5f5f5")
        
        # Core State
        self.maze_gen = None
        self.grid = None
        self.is_solving = False
        self.is_playing = False
        self.player_pos = None
        self.start_time = None
        self.distance_map = None
        self._stop_solving = threading.Event()  # Terminate flag
        
        # Configuration
        self.cell_size = 20
        self.setting_point = "start"
        
        self.setup_ui()
        self.setup_bindings()

    def setup_ui(self):
        # Apply style
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Treeview.Heading", font=("Helvetica", 10, "bold"))
        style.configure("TButton", font=("Helvetica", 10))
        
        # Main Paned Window
        self.paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True)
        
        # --- Left Panel: Controls ---
        control_scroll = ttk.Frame(self.paned, padding="10")
        self.paned.add(control_scroll, weight=1)
        
        ttk.Label(control_scroll, text="Maze Control Center", font=("Helvetica", 16, "bold")).pack(pady=10)
        
        # Configuration Group
        cfg_frame = ttk.LabelFrame(control_scroll, text="Maze Configuration", padding="5")
        cfg_frame.pack(fill=tk.X, pady=5)
        
        row1 = ttk.Frame(cfg_frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="Size:").pack(side=tk.LEFT)
        self.size_var = tk.IntVar(value=20)
        tk.Scale(row1, from_=5, to=200, variable=self.size_var, orient=tk.HORIZONTAL, bg="#f5f5f5").pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        row2 = ttk.Frame(cfg_frame)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="Seed:").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar(value="42")
        ttk.Entry(row2, textvariable=self.seed_var, width=10).pack(side=tk.LEFT, padx=5)

        # Algorithms Group
        algo_frame = ttk.LabelFrame(control_scroll, text="Algorithms", padding="5")
        algo_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(algo_frame, text="Generation:").pack(fill=tk.X)
        self.gen_algo_var = tk.StringVar(value="backtracker")
        ttk.Combobox(algo_frame, textvariable=self.gen_algo_var, values=("backtracker", "binary_tree", "sidewinder")).pack(fill=tk.X, pady=2)
        
        ttk.Label(algo_frame, text="Solving:").pack(fill=tk.X)
        self.solve_algo_var = tk.StringVar(value="astar_manhattan")
        ttk.Combobox(algo_frame, textvariable=self.solve_algo_var, 
                     values=("dfs", "bfs", "astar_manhattan", "astar_euclidean", "gbfs", "ucs", "value_iteration", "policy_iteration")).pack(fill=tk.X, pady=2)
        
        # Interaction Mode
        interact_frame = ttk.LabelFrame(control_scroll, text="Interaction Mode", padding="5")
        interact_frame.pack(fill=tk.X, pady=5)
        self.mode_var = tk.StringVar(value="start")
        ttk.Radiobutton(interact_frame, text="Set Start", variable=self.mode_var, value="start").pack(side=tk.LEFT)
        ttk.Radiobutton(interact_frame, text="Set Goal", variable=self.mode_var, value="end").pack(side=tk.LEFT)
        
        # Action Buttons
        act_frame = ttk.Frame(control_scroll)
        act_frame.pack(fill=tk.X, pady=10)
        
        self.gen_btn = ttk.Button(act_frame, text="Generate Maze", command=self.generate_maze)
        self.gen_btn.pack(fill=tk.X, pady=2)
        
        self.play_btn = ttk.Button(act_frame, text="Start Play Mode", command=self.toggle_play_mode)
        self.play_btn.pack(fill=tk.X, pady=2)
        
        self.solve_btn = ttk.Button(act_frame, text="Auto Solve", command=self.solve_maze)
        self.solve_btn.pack(fill=tk.X, pady=2)
        
        self.stop_btn = ttk.Button(act_frame, text="⬛ Terminate Autosolve", command=self.terminate_solve, state=tk.DISABLED)
        self.stop_btn.pack(fill=tk.X, pady=2)
        
        self.heatmap_btn = ttk.Button(act_frame, text="Show Heatmap", command=self.show_heatmap)
        self.heatmap_btn.pack(fill=tk.X, pady=2)
        
        self.export_btn = ttk.Button(act_frame, text="Export Image", command=self.export_image)
        self.export_btn.pack(fill=tk.X, pady=2)
        
        # Timer
        stats_frame = ttk.LabelFrame(control_scroll, text="Game Timer", padding="5")
        stats_frame.pack(fill=tk.X, pady=5)
        self.timer_label = ttk.Label(stats_frame, text="Time: 00:00", font=("Courier", 14, "bold"))
        self.timer_label.pack(pady=5)
        
        # Speed Control
        ttk.Label(control_scroll, text="Animation Speed:").pack(fill=tk.X)
        self.speed_var = tk.DoubleVar(value=0.8)
        tk.Scale(control_scroll, from_=0, to=1, resolution=0.1, variable=self.speed_var, orient=tk.HORIZONTAL, bg="#f5f5f5").pack(fill=tk.X)

        # Instructions
        ttk.Label(control_scroll, text="Controls:\nArrows/WASD: Move\nT: Show Hint\nClick: Place Point", 
                  font=("Helvetica", 9), justify=tk.LEFT, foreground="#666").pack(pady=20)
        
        # --- Right Panel: Canvas + Stats Table ---
        right_main = ttk.Frame(self.paned, padding="5")
        self.paned.add(right_main, weight=4)
        
        # Canvas Frame (Top)
        self.canvas_frame = ttk.Frame(right_main)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(self.canvas_frame, bg="#ffffff", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Bottom Info Frame
        info_frame = ttk.Frame(right_main, height=250)
        info_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=5)
        
        # Tabs for Stats and Logs
        self.notebook = ttk.Notebook(info_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Statistics Table
        self.table_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.table_frame, text="Algorithm Metrics")
        
        cols = ("Algorithm", "Status", "Path Length", "Expanded", "Effort (Nodes/Iter)", "Time (s)", "Memory (KB)")
        self.stats_table = ttk.Treeview(self.table_frame, columns=cols, show='headings', height=6)
        for col in cols:
            self.stats_table.heading(col, text=col)
            self.stats_table.column(col, width=140, anchor=tk.CENTER)
        # Tag colours for success / failure / terminated
        self.stats_table.tag_configure('success', foreground='#1e8449')
        self.stats_table.tag_configure('failed', foreground='#c0392b')
        self.stats_table.tag_configure('terminated', foreground='#d35400')
        
        table_scroll = ttk.Scrollbar(self.table_frame, orient=tk.VERTICAL, command=self.stats_table.yview)
        self.stats_table.configure(yscroll=table_scroll.set)
        self.stats_table.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        table_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Tab 2: Console Logs
        self.log_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.log_frame, text="System Logs")
        
        self.stats_text = tk.Text(self.log_frame, height=6, wrap=tk.WORD, font=("Courier", 9), bg="#1e1e1e", fg="#d4d4d4")
        log_scroll = ttk.Scrollbar(self.log_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscroll=log_scroll.set)
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def setup_bindings(self):
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.root.bind("<KeyPress>", self.on_key_press)

    def log_stats(self, message):
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.insert(tk.END, f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}\n")
        self.stats_text.see(tk.END)
        self.stats_text.config(state=tk.DISABLED)

    def update_table(self, algo, res, status='success'):
        """Insert a result row. status: 'success', 'failed', or 'terminated'."""
        status_label_map = {'success': '✅ Solved', 'failed': '❌ Failed', 'terminated': '🛑 Terminated'}
        label = status_label_map.get(status, status)
        self.stats_table.insert("", 0, values=(
            algo.upper(),
            label,
            res.get('steps', 'N/A'),
            len(res.get('explored', [])),
            res.get('nodes', 'N/A'),
            f"{res.get('time', 0):.4f}",
            f"{res.get('memory', 0)/1024:.2f}"
        ), tags=(status,))

    def update_timer(self):
        if self.is_playing and self.start_time:
            now = time.time()
            elapsed = int(now - self.start_time)
            mins = elapsed // 60
            secs = elapsed % 60
            self.timer_label.config(text=f"Time: {mins:02d}:{secs:02d}")
            self.root.after(1000, self.update_timer)

    def on_key_press(self, event):
        if not self.is_playing or not self.player_pos:
            if event.keysym.lower() == 't' and self.is_playing:
                self.show_hint()
            return

        curr_r, curr_c = self.player_pos
        move = None
        key = event.keysym.lower()
        if key in ('up', 'w'): move = (-1, 0)
        elif key in ('down', 's'): move = (1, 0)
        elif key in ('left', 'a'): move = (0, -1)
        elif key in ('right', 'd'): move = (0, 1)
        elif key == 't':
            self.show_hint()
            return

        if move:
            nr, nc = curr_r + move[0], curr_c + move[1]
            if 0 <= nr < self.grid.shape[0] and 0 <= nc < self.grid.shape[1] and self.grid[nr, nc] == 0:
                self.player_pos = (nr, nc)
                self.draw_grid_with_player()
                if self.player_pos == self.maze_gen.goal_pos:
                    self.end_game()

    def toggle_play_mode(self):
        if not self.maze_gen: return
        if self.is_playing:
            self.is_playing = False
            self.play_btn.config(text="Start Play Mode")
            self.log_stats("Game Mode disabled.")
            self.draw_grid()
        else:
            self.is_playing = True
            self.is_solving = False
            self.play_btn.config(text="Stop Play Mode")
            self.player_pos = self.maze_gen.start_pos
            self.start_time = time.time()
            self.update_timer()
            self.draw_grid_with_player()
            self.log_stats("Game Mode enabled! Reach the red cell.")

    def end_game(self):
        self.is_playing = False
        duration = int(time.time() - self.start_time)
        self.play_btn.config(text="Start Play Mode")
        messagebox.showinfo("Goal Reached!", f"Congratulations! You solved the maze in {duration} seconds.")
        self.log_stats(f"Manual solve completed in {duration}s.")
        self.draw_grid()

    def show_hint(self):
        if not self.is_playing or not self.player_pos: return
        self.log_stats("Finding hint...")
        res = solvers.a_star(self.grid, self.player_pos, self.maze_gen.goal_pos, solvers.manhattan_distance)
        if res['path']:
            self.draw_grid_with_player(hint_path=res['path'])
        else:
            self.log_stats("No path available from here!")

    def on_canvas_click(self, event):
        if not self.maze_gen or self.is_solving or self.is_playing: return
        rows, cols = self.grid.shape
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        offset_x = (cw - cols * self.cell_size) // 2
        offset_y = (ch - rows * self.cell_size) // 2
        col = (event.x - offset_x) // self.cell_size
        row = (event.y - offset_y) // self.cell_size
        if 0 <= row < rows and 0 <= col < cols:
            if self.mode_var.get() == "start":
                self.maze_gen.start_pos = (row, col)
            else:
                self.maze_gen.goal_pos = (row, col)
            self.grid[row, col] = 0
            self.draw_grid()

    def draw_grid_with_player(self, hint_path=None):
        self.draw_grid(hint_path=hint_path)
        if self.player_pos:
            r, c = self.player_pos
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            rows, cols = self.grid.shape
            offset_x = (cw - cols * self.cell_size) // 2
            offset_y = (ch - rows * self.cell_size) // 2
            x1 = offset_x + c * self.cell_size
            y1 = offset_y + r * self.cell_size
            self.canvas.create_oval(x1+2, y1+2, x1+self.cell_size-2, y1+self.cell_size-2, fill="#9b59b6", outline="#8e44ad")

    def draw_grid(self, highlight=None, hint_path=None):
        self.canvas.delete("all")
        if self.grid is None: return
        rows, cols = self.grid.shape
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 100: cw, ch = 800, 750
        self.cell_size = min((cw - 40) // cols, (ch - 40) // rows)
        self.cell_size = max(self.cell_size, 1)
        offset_x = (cw - cols * self.cell_size) // 2
        offset_y = (ch - rows * self.cell_size) // 2
        for r in range(rows):
            for c in range(cols):
                color = "black" if self.grid[r, c] == 1 else "white"
                if highlight and (r, c) in highlight:
                    color = highlight[(r, c)]
                if hint_path and (r, c) in hint_path:
                    if (r, c) != self.maze_gen.start_pos and (r, c) != self.maze_gen.goal_pos:
                        color = "#f1c40f"
                if (r, c) == self.maze_gen.start_pos: 
                    color = "#00ff00" # Neon Green
                elif (r, c) == self.maze_gen.goal_pos: 
                    color = "#ff0000" # Vivid Red
                
                if self.grid[r, c] == 1 or color != "white":
                    x1 = offset_x + c * self.cell_size
                    y1 = offset_y + r * self.cell_size
                    
                    # Draw cell
                    self.canvas.create_rectangle(x1, y1, x1+self.cell_size, y1+self.cell_size, 
                                                 fill=color, outline="gray" if self.cell_size > 10 else "", tags="cell")
                    
                    # Add Labels for Start and Goal if cell is big enough
                    if self.cell_size > 15:
                        if (r, c) == self.maze_gen.start_pos:
                            self.canvas.create_text(x1 + self.cell_size//2, y1 + self.cell_size//2, 
                                                    text="S", fill="black", font=("Helvetica", int(self.cell_size*0.7), "bold"))
                        elif (r, c) == self.maze_gen.goal_pos:
                            self.canvas.create_text(x1 + self.cell_size//2, y1 + self.cell_size//2, 
                                                    text="G", fill="white", font=("Helvetica", int(self.cell_size*0.7), "bold"))

    def generate_maze(self):
        try:
            sz = self.size_var.get()
            seed = int(self.seed_var.get()) if self.seed_var.get() else None
            self.maze_gen = MazeGenerator(sz, sz, seed=seed)
            self.grid = self.maze_gen.generate(method=self.gen_algo_var.get())
            self.is_playing = False
            self.player_pos = None
            self.play_btn.config(text="Start Play Mode")
            self.draw_grid()
            self.log_stats(f"Generated {sz}x{sz} maze ({self.gen_algo_var.get()})")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def show_heatmap(self):
        if self.grid is None: return
        self.log_stats("Rendering heatmap...")
        dist_map = solvers.get_distance_map(self.grid, self.maze_gen.start_pos)
        max_dist = max(dist_map.values()) if dist_map else 1
        cmap = cm.get_cmap('plasma')
        highlight = {}
        for pos, dist in dist_map.items():
            norm = dist / max_dist
            rgba = cmap(norm)
            highlight[pos] = '#%02x%02x%02x' % (int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255))
        self.draw_grid(highlight=highlight)

    def terminate_solve(self):
        """Signal the solver thread to stop."""
        if self.is_solving:
            self._stop_solving.set()
            self.log_stats("⬛ Terminate requested — stopping solver...")
            self.stop_btn.config(state=tk.DISABLED)

    def solve_maze(self):
        if not self.maze_gen or self.is_solving: return
        self._stop_solving.clear()  # Reset the stop flag
        self.is_solving = True
        self.is_playing = False
        self.play_btn.config(state=tk.DISABLED)
        self.gen_btn.config(state=tk.DISABLED)
        self.solve_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)  # Enable terminate button
        self.draw_grid()  # Clear previous paths/exploration
        threading.Thread(target=self._run_solver_thread, daemon=True).start()

    def _finish_solving(self):
        """Re-enable all buttons after solving completes or is terminated."""
        self.is_solving = False
        self.root.after(0, lambda: self.play_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.gen_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.solve_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))

    def _run_solver_thread(self):
        algo = self.solve_algo_var.get()
        solver_map = {
            "dfs": (solvers.dfs, []),
            "bfs": (solvers.bfs, []),
            "astar_manhattan": (solvers.a_star, [solvers.manhattan_distance]),
            "astar_euclidean": (solvers.a_star, [solvers.euclidean_distance]),
            "gbfs": (solvers.a_star, [solvers.manhattan_distance, 0.0, 1.0]),
            "ucs": (solvers.a_star, [None, 1.0, 0.0]),
            "value_iteration": (solvers.value_iteration, []),
            "policy_iteration": (solvers.policy_iteration, [])
        }
        func, args = solver_map.get(algo, (solvers.bfs, []))
        self.log_stats(f"Initiating {algo}...")
        
        start_t = time.time()
        res = None
        row_status = 'success'
        
        try:
            res = func(self.grid, self.maze_gen.start_pos, self.maze_gen.goal_pos, *args)
        except Exception as e:
            elapsed = time.time() - start_t
            self.log_stats(f"❌ {algo} raised an error: {e}")
            # Record failure metrics
            res = {'solved': False, 'path': [], 'explored': [], 'steps': 0, 'nodes': 0, 'time': elapsed, 'memory': 0}
            row_status = 'failed'
        
        # Check if terminated during the solver call (stop flag was set)
        if self._stop_solving.is_set():
            elapsed = time.time() - start_t
            self.log_stats("🛑 Autosolve was terminated by user.")
            if res is None:
                res = {'solved': False, 'path': [], 'explored': [], 'steps': 0, 'nodes': 0, 'time': elapsed, 'memory': 0}
            row_status = 'terminated'
        
        if res is None:
            self._finish_solving()
            return
        
        # Phase 1: Exploration animation (only if not terminated)
        if row_status == 'success' and res.get('explored'):
            self.log_stats("Step 1: Rapid Mapping...")
            self._animate_exploration(res['explored'])
        
        # Phase 2: Path animation
        if res.get('solved') and res.get('path'):
            self.log_stats("Step 2: Optimal Path Identification...")
            self._animate_path(res['path'])
            self.log_stats(f"✅ Success! Time: {res['time']:.4f}s | Path: {res['steps']} steps")
        elif res.get('solved') is False or not res.get('path'):
            # Solver ran but found no path or failed to converge
            if row_status == 'success': # Only change if not already failed/terminated
                self.log_stats("⚠️ No path found — maze may be unsolvable or solver failed to converge.")
                row_status = 'failed'
                res['solved'] = False
        
        # Always record metrics (success, failure, or terminated)
        self.root.after(0, lambda r=res, s=row_status: self.update_table(algo, r, s))
        self.root.after(0, lambda: self.notebook.select(0))  # Switch to metrics tab
        self._finish_solving()

    def _animate_exploration(self, explored):
        rows, cols = self.grid.shape
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        offset_x = (cw - cols * self.cell_size) // 2
        offset_y = (ch - rows * self.cell_size) // 2
        
        # High speed batching
        speed_modifier = max(0.01, (1.0 - self.speed_var.get()))
        batch_size = max(1, int(len(explored) / (50 if self.speed_var.get() > 0.5 else 100)))
        delay = speed_modifier * 0.02
        
        for i, (r, c) in enumerate(explored):
            if self._stop_solving.is_set(): break  # Respect terminate
            if (r, c) == self.maze_gen.start_pos or (r, c) == self.maze_gen.goal_pos: continue
            x1, y1 = offset_x + c * self.cell_size, offset_y + r * self.cell_size
            self.root.after(0, lambda x1=x1, y1=y1: self.canvas.create_rectangle(
                x1, y1, x1+self.cell_size, y1+self.cell_size, fill="#d1eaed", outline=""))
            
            if i % batch_size == 0 and delay > 0:
                time.sleep(delay)
        if not self._stop_solving.is_set():
            time.sleep(0.2)

    def _animate_path(self, path):
        rows, cols = self.grid.shape
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        offset_x = (cw - cols * self.cell_size) // 2
        offset_y = (ch - rows * self.cell_size) // 2
        
        speed_modifier = max(0.01, (1.0 - self.speed_var.get()))
        batch_size = max(1, int(len(path) / 20))
        delay = speed_modifier * 0.05
        
        for i, (r, c) in enumerate(path):
            if self._stop_solving.is_set(): break  # Respect terminate
            if (r, c) == self.maze_gen.start_pos or (r, c) == self.maze_gen.goal_pos: continue
            x1, y1 = offset_x + c * self.cell_size, offset_y + r * self.cell_size
            self.root.after(0, lambda x1=x1, y1=y1: self.canvas.create_rectangle(
                x1, y1, x1+self.cell_size, y1+self.cell_size, fill="#f1c40f", outline=""))
            if i % batch_size == 0 and delay > 0:
                time.sleep(delay)

    def export_image(self):
        if self.grid is None: return
        file_path = filedialog.asksaveasfilename(defaultextension=".ps", filetypes=[("PostScript", "*.ps")])
        if file_path:
            self.canvas.postscript(file=file_path, colormode='color')
            self.log_stats(f"Exported to {file_path}")
            messagebox.showinfo("Export Success", "Maze saved as PostScript.")

if __name__ == "__main__":
    root = tk.Tk()
    gui = MazeGUI(root)
    root.mainloop()

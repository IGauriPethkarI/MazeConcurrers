import random
import csv
import matplotlib.pyplot as plt
import numpy as np

class MazeGenerator:
    """
    Generates a maze using various algorithms.
    Grid encoding:
    1 = wall
    0 = free path
    """
    def __init__(self, width, height, seed=None):
        self.width = width
        self.height = height
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        # Grid dimensions: (2*h + 1) x (2*w + 1)
        self.grid = np.ones((2 * height + 1, 2 * width + 1), dtype=int)
        self.start_pos = (1, 0)
        self.goal_pos = (2 * height - 1, 2 * width)

    def generate(self, method="backtracker", start=None, goal=None):
        """
        Generates the maze and sets start/goal points.
        methods: "backtracker", "binary_tree", "sidewinder"
        """
        # Reset grid
        self.grid.fill(1)
        
        if method == "backtracker":
            self._recursive_backtrack(1, 1)
        elif method == "binary_tree":
            self._binary_tree()
        elif method == "sidewinder":
            self._sidewinder()
        else:
            raise ValueError(f"Unknown generation method: {method}")
        
        # Get all passage cells (grid == 0) for internal points
        passages = list(zip(*np.where(self.grid == 0)))
        
        def get_random_point():
            # 50% chance to pick an "edge" point (classic entry/exit style)
            # 50% chance to pick an "internal" passage point
            if random.random() < 0.5:
                # Random side: 0=Top, 1=Bottom, 2=Left, 3=Right
                side = random.randint(0, 3)
                if side == 0: return (0, random.randint(1, 2 * self.width - 1))
                if side == 1: return (2 * self.height, random.randint(1, 2 * self.width - 1))
                if side == 2: return (random.randint(1, 2 * self.height - 1), 0)
                return (random.randint(1, 2 * self.height - 1), 2 * self.width)
            else:
                return random.choice(passages)

        # Randomize Start point if not provided
        if start is None:
            start = get_random_point()
        
        self.grid[start] = 0
        self.start_pos = start
        
        # Ensure start is connected if it was a wall
        self._carve_to_nearest_passage(start)

        # Randomize Goal point if not provided
        if goal is None:
            min_dist = (self.width + self.height) // 2
            max_attempts = 20
            for _ in range(max_attempts):
                goal = get_random_point()
                if abs(goal[0]-start[0]) + abs(goal[1]-start[1]) >= min_dist:
                    break
                    
        self.grid[goal] = 0
        self.goal_pos = goal
        self._carve_to_nearest_passage(goal)
        
        return self.grid

    def _carve_to_nearest_passage(self, pos):
        """If a point is on a wall, connect it to the nearest existing passage."""
        r, c = pos
        if any(self.grid[nr, nc] == 0 for nr, nc in self._get_potential_neighbors(r, c)):
            return # Already connected
            
        # Carve to the closest odd-numbered cell (internal passage nodes)
        target_r = 1 if r == 0 else (2*self.height-1 if r == 2*self.height else r)
        target_c = 1 if c == 0 else (2*self.width-1 if c == 2*self.width else c)
        
        # Ensure target is odd (internal node)
        target_r = (target_r // 2) * 2 + 1 if target_r % 2 == 0 else target_r
        target_c = (target_c // 2) * 2 + 1 if target_c % 2 == 0 else target_c
        
        # Simple straight line carve
        curr_r, curr_c = r, c
        while curr_r != target_r:
            curr_r += 1 if target_r > curr_r else -1
            self.grid[curr_r, curr_c] = 0
        while curr_c != target_c:
            curr_c += 1 if target_c > curr_c else -1
            self.grid[curr_r, curr_c] = 0

    def _get_potential_neighbors(self, r, c):
        ns = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid.shape[0] and 0 <= nc < self.grid.shape[1]:
                ns.append((nr, nc))
        return ns

    def _recursive_backtrack(self, start_r, start_c):
        stack = [(start_r, start_c)]
        self.grid[start_r, start_c] = 0
        
        while stack:
            r, c = stack[-1]
            directions = [(0, 2), (0, -2), (2, 0), (-2, 0)]
            random.shuffle(directions)
            
            found = False
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 < nr < 2 * self.height and 0 < nc < 2 * self.width and self.grid[nr, nc] == 1:
                    # Carve the path
                    self.grid[r + dr // 2, c + dc // 2] = 0
                    self.grid[nr, nc] = 0
                    stack.append((nr, nc))
                    found = True
                    break
            
            if not found:
                stack.pop()

    def _binary_tree(self):
        """
        Binary Tree algorithm: For each cell, randomly carve North or East.
        Creates a strong diagonal bias.
        """
        for r in range(1, 2 * self.height, 2):
            for c in range(1, 2 * self.width, 2):
                self.grid[r, c] = 0
                neighbors = []
                # North
                if r > 1: neighbors.append((-1, 0))
                # East
                if c < 2 * self.width - 1: neighbors.append((0, 1))
                
                if neighbors:
                    dr, dc = random.choice(neighbors)
                    self.grid[r + dr, c + dc] = 0

    def _sidewinder(self):
        """
        Sidewinder algorithm: Similar to Binary Tree but avoids North-bias by 
        grouping horizontal runs and picking one to carve North.
        """
        for r in range(1, 2 * self.height, 2):
            run = []
            for c in range(1, 2 * self.width, 2):
                self.grid[r, c] = 0
                run.append((r, c))
                
                at_east_boundary = (c == 2 * self.width - 1)
                at_north_boundary = (r == 1)
                
                should_close_run = at_east_boundary or (not at_north_boundary and random.getrandbits(1))
                
                if should_close_run:
                    if not at_north_boundary:
                        # Carve North from a random cell in the current run
                        tr, tc = random.choice(run)
                        self.grid[tr - 1, tc] = 0
                    run = []
                else:
                    # Carve East
                    self.grid[r, c + 1] = 0

    def get_neighbors(self, r, c):
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid.shape[0] and 0 <= nc < self.grid.shape[1] and self.grid[nr, nc] == 0:
                neighbors.append((nr, nc))
        return neighbors

    def save_to_csv(self, filename):
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(self.grid)

    def visualize(self, filename=None, path=None, explored=None):
        plt.figure(figsize=(10, 10))
        plt.imshow(self.grid, cmap='binary')
        
        # Plot explored nodes in light blue
        if explored:
            # Handle list of explored coordinates
            ey, ex = zip(*explored) if explored else ([], [])
            plt.scatter(ex, ey, color='lightblue', s=2, alpha=0.5, label='Explored')
            
        # Plot final path in red
        if path:
            py, px = zip(*path)
            plt.plot(px, py, color='red', linewidth=2, label='Path')
            
        plt.plot(self.start_pos[1], self.start_pos[0], 'go', label='Start')
        plt.plot(self.goal_pos[1], self.goal_pos[0], 'bo', label='Goal')
        
        plt.legend(loc='upper right')
        plt.xticks([])
        plt.yticks([])
        if filename:
            plt.savefig(filename, bbox_inches='tight')
        plt.close() # Close to avoid memory issues in loops

if __name__ == "__main__":
    gen = MazeGenerator(10, 10, seed=42)
    # Test Sidewinder
    gen.generate(method="sidewinder")
    gen.visualize()

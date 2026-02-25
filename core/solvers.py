import heapq
import time
import tracemalloc
import collections
import numpy as np

def get_edges(maze, currentPosition):
    if hasattr(maze, 'get_edges'):
        return maze.get_edges(*currentPosition)
    
    r, c = currentPosition
    grid = maze.grid if hasattr(maze, 'grid') else maze
    edges = []
    
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if (0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and grid[nr, nc] == 0):
            edges.append((nr, nc))
    return edges

def get_neighbors(maze, pos):
    """Alias for get_edges to maintain compatibility."""
    return get_edges(maze, pos)

def distance_map(maze, startNode):
    queue = collections.deque([(startNode, 0)])
    distances = {startNode: 0}
    
    while queue: 
        currentNode, distance = queue.popleft()
        
        for edge in get_edges(maze, currentNode):
            if edge not in distances:
                distances[edge] = distance + 1
                queue.append((edge, distance + 1))
                
    return distances

def get_distance_map(maze, start):
    """Alias for distance_map to maintain compatibility."""
    return distance_map(maze, start)

def bfs(maze, startNode, endNode):
    tracemalloc.start()
    start_time = time.time()
    frontier = collections.deque([startNode])
    nodes_visited = {startNode}
    parent_node = {startNode: None}

    node_expanded = 0
    explored_path = []
    path = None
    
    while frontier:
        currentNode = frontier.popleft()
        explored_path.append(currentNode)
        node_expanded += 1
        
        if currentNode == endNode:
            path = []
            while currentNode: 
                path.append(currentNode)
                currentNode = parent_node[currentNode]
            path = path[::-1]
            break
            
        for edge in get_edges(maze, currentNode):
            if edge not in nodes_visited:
                nodes_visited.add(edge)
                parent_node[edge] = currentNode
                frontier.append(edge)
                
    t = time.time() - start_time
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return {
        "solved": True if path else False,
        "path": path if path else [],
        "explored": explored_path,
        "steps": len(path) if path else 0,
        "nodes": len(nodes_visited),
        "time": t,
        "memory": peak
    }

def dfs(maze, startNode, endNode):
    tracemalloc.start()
    startTime = time.time()
    
    frontier = [startNode]
    nodes_visited = {startNode}
    parent = {startNode: None}

    exploredPaths = []
    nodes_expanded = 0
    while frontier:
        currentNode = frontier.pop()
        exploredPaths.append(currentNode)
        nodes_expanded += 1

        if currentNode == endNode:
            path = []
            while currentNode:
                path.append(currentNode)
                currentNode = parent[currentNode]
            path = path[::-1]
            break
        for edge in get_edges(maze, currentNode):
            if edge not in nodes_visited:
                nodes_visited.add(edge)
                parent[edge] = currentNode
                frontier.append(edge)
                
    t = time.time() - startTime
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return {
        "solved": True if path else False,
        "path": path if path else [],
        "explored": exploredPaths,
        "steps": len(path) if path else 0,
        "nodes": len(nodes_visited),
        "time": t,
        "memory": peak
    }

def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def euclidean_distance(a, b):
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2)**0.5

def a_star(maze, startNode, endNode, heuristic, weight_g=1.0, weight_h=1.0):
    tracemalloc.start()
    start_time = time.time()
    frontier = []
    
    h_start = heuristic(startNode, endNode) if heuristic else 0
    heapq.heappush(frontier, (weight_h * h_start, startNode))
    parent_node = {startNode: None}
    g_score = {startNode: 0}
    closed_set = set()
    nodes_expanded = 0
    explored_paths = []
    
    path = None
    while frontier:
        _, currentNode = heapq.heappop(frontier)
        
        if currentNode in closed_set:
            continue
        closed_set.add(currentNode)
        explored_paths.append(currentNode)
        nodes_expanded += 1
        
        if currentNode == endNode:
            path = []
            while currentNode:
                path.append(currentNode)
                currentNode = parent_node[currentNode]
            path = path[::-1]
            break
        
        for edge in get_edges(maze, currentNode):
            estimated_g_score = g_score[currentNode] + 1
            if edge not in g_score or estimated_g_score < g_score[edge]:
                parent_node[edge] = currentNode
                g_score[edge] = estimated_g_score
                h_score = heuristic(edge, endNode) if heuristic else 0
                f_score = weight_g * estimated_g_score + weight_h * h_score
                heapq.heappush(frontier, (f_score, edge))
                
    t = time.time() - start_time
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    return {
        "solved": True if path else False,
        "path": path if path else [],
        "explored": explored_paths,
        "steps": len(path) if path else 0,
        "nodes": nodes_expanded,
        "time": t,
        "memory": peak
    }

def value_iteration(maze, startNode, endNode, gamma=0.99, epsilon=1e-6,
                    iteration_limit=10000, step_cost=-0.04,
                    goal_reward=10.0):
    tracemalloc.start()
    start_time = time.time()

    grid = maze.grid if hasattr(maze, 'grid') else maze
    rows, cols = grid.shape
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    R = np.full((rows, cols), step_cost)
    R[endNode] = goal_reward
    R[grid == 1] = 0.0

    V = np.zeros((rows, cols))
    V[endNode] = goal_reward

    explored_nodes = []
    iterations = 0

    while True:
        delta = 0.0
        new_V = V.copy()
        changed_this_iter = []

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] == 1 or (r, c) == endNode:
                    continue

                best_val = -float('inf')
                for dr, dc in actions:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                        val = R[r, c] + gamma * V[nr, nc]
                    else:
                        val = R[r, c] + gamma * V[r, c] - 0.1
                    best_val = max(best_val, val)

                new_V[r, c] = best_val
                d = abs(V[r, c] - best_val)
                if d > epsilon:
                    changed_this_iter.append((r, c))
                delta = max(delta, d)

        V = new_V
        iterations += 1
        if iterations == 1 or iterations % 5 == 0:
            explored_nodes.extend(changed_this_iter)

        if delta < epsilon or iterations >= iteration_limit:
            break

    
    path = []
    currentNode = startNode
    visited_path = set()
    solved = False

    while currentNode != endNode and len(path) < rows * cols:
        if currentNode in visited_path:
            break
        visited_path.add(currentNode)
        path.append(currentNode)

        r, c = currentNode
        best_val = -float('inf')
        best_next = None

        for dr, dc in actions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                if V[nr, nc] > best_val:
                    best_val = V[nr, nc]
                    best_next = (nr, nc)

        if best_next is None:
            break
        currentNode = best_next

    if currentNode == endNode:
        path.append(endNode)
        solved = True
    else:
        if currentNode == endNode:
            solved = True
        else:
            path = [] 

    t = time.time() - start_time
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "solved": solved,
        "path": path if solved else [],
        "explored": list(dict.fromkeys(explored_nodes)),
        "steps": len(path) if solved else 0,
        "nodes": iterations,
        "time": t,
        "memory": peak
    }


def policy_iteration(maze, start, end, gamma=0.99, iterations_limit=500,
                     step_cost=-0.04, goal_reward=10.0):
    tracemalloc.start()
    start_time = time.time()

    grid = maze.grid if hasattr(maze, 'grid') else maze
    rows, cols = grid.shape
    actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    R = np.full((rows, cols), step_cost)
    R[end] = goal_reward
    R[grid == 1] = 0.0

    V = np.zeros((rows, cols))
    V[end] = goal_reward
    policy = np.random.randint(0, 4, size=(rows, cols))

    explored_nodes = []
    iterations = 0

    def policy_eval():
        for _ in range(500):
            delta = 0.0
            for r in range(rows):
                for c in range(cols):
                    if grid[r, c] == 1 or (r, c) == end:
                        continue
                    dr, dc = actions[policy[r, c]]
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                        new_v = R[r, c] + gamma * V[nr, nc]
                    else:
                        new_v = R[r, c] + gamma * V[r, c] - 0.1
                    delta = max(delta, abs(V[r, c] - new_v))
                    V[r, c] = new_v
            if delta < 1e-4:
                break

    while True:
        policy_eval()

        policy_stable = True
        changed_this_iter = []

        for r in range(rows):
            for c in range(cols):
                if grid[r, c] == 1 or (r, c) == end:
                    continue

                old_action = policy[r, c]
                best_val = -float('inf')
                best_a = old_action

                for ai, (dr, dc) in enumerate(actions):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                        val = R[r, c] + gamma * V[nr, nc]
                    else:
                        val = R[r, c] + gamma * V[r, c] - 0.1

                    if val > best_val:
                        best_val = val
                        best_a = ai

                policy[r, c] = best_a
                if best_a != old_action:
                    policy_stable = False
                    changed_this_iter.append((r, c))

        explored_nodes.extend(changed_this_iter)
        iterations += 1
        if policy_stable or iterations >= iterations_limit:
            break

    path = []
    currentNode = start
    visited_path = set()
    solved = False

    while currentNode != end and len(path) < rows * cols:
        if currentNode in visited_path:
            break
        visited_path.add(currentNode)
        path.append(currentNode)

        r, c = currentNode
        dr, dc = actions[policy[r, c]]
        nr, nc = r + dr, c + dc

        if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
            currentNode = (nr, nc)
        else:
            best_val = -float('inf')
            best_next = None
            for dr2, dc2 in actions:
                nr2, nc2 = r + dr2, c + dc2
                if 0 <= nr2 < rows and 0 <= nc2 < cols and grid[nr2, nc2] == 0:
                    if V[nr2, nc2] > best_val:
                        best_val = V[nr2, nc2]
                        best_next = (nr2, nc2)
            if best_next is None:
                break
            currentNode = best_next

    if currentNode == end:
        path.append(end)
        solved = True
    else:
        path = []

    t = time.time() - start_time
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "solved": solved,
        "path": path if solved else [],
        "explored": list(dict.fromkeys(explored_nodes)),
        "steps": len(path) if solved else 0,
        "nodes": iterations,
        "time": t,
        "memory": peak
    }

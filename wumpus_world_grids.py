actions = ['^', 'v', '<', '>']

reverse = {
    '>': '<',
    '<': '>',
    '^': 'v',
    'v': '^'
}

grid1 = [
    [' ', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ',' ', 1800, ' '],
    [' ', ' ', ' ', '', 'S', ' '],
    [' ', ' ', ' ', 'S', 'W', 'S'],
    [' ', ' ', ' ', ' ', 'S', ' '],
    ['entry', ' ', ' ', ' ', ' ', ' '],
]

grid2 = [
    [' ', 10, ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', 1700, ' '],
    [-5, ' ', ' ', ' ', 'S', ' '],
    [20, ' ', ' ', 'S', 'W', 'S'],
    [' ', ' ', ' ', ' ', 'S', -20],
    ['entry', ' ', ' ', ' ', ' ', ' '],
]

class Grid:
    def __init__(self, grid, actions, reverse):
        self.grid = grid
        self.actions = actions
        self.reverse = reverse

    def get_size(self):
        return (len(self.grid), len(self.grid[0]))
    
    def get_state(self, x, y):
        return self.grid[x][y]
    
    def is_wumpus(self, state):
        x, y = state
        return self.get_state(x, y) == 'W'

    def get_all_states(self):
        states = []
        for i in range(len(self.grid)):
            for j in range(len(self.grid[0])):
                states.append((i, j))
        return states
    
    def get_reward(self, x, y):
        state = self.grid[x][y]
        if state == 'entry':
            return 0
        elif state == ' ':
            return 0
        elif state == 'S':
            return -1
        elif state == 'W':
            return -1000
        elif isinstance(state, int):
            return state    
        else:
            return 0
        
    def get_neighbor_states(self, state):
        neighbors = {}
        x = state[0]
        y = state[1]
        for i in range(len(self.grid)):
            for j in range(len(self.grid[0])):
                if i == x+1 and j == y:
                    neighbors[(i, j)] = 'v'
                elif i == x-1 and j == y:
                    neighbors[(i, j)] = '^'
                elif i == x and j == y+1:
                    neighbors[(i, j)] = '>'
                elif i == x and j == y-1:
                    neighbors[(i, j)] = '<'
        neighbors[state] = 'stall'
        return neighbors
    
    def try_move(self, state, action):
        x, y = state
        rows, cols = len(self.grid), len(self.grid[0])
        if action == '^' and x > 0:
            return (x-1, y)
        elif action == 'v' and x < rows - 1:
            return (x+1, y)
        elif action == '<' and y > 0:
            return (x, y-1)
        elif action == '>' and y < cols - 1:
            return (x, y+1)
        else:
            return state
    
    def take_step(self, state, action):
        import random
        p = random.random()
        if p < 0.7:
            actual_action = action
        elif p < 0.85:
            actual_action = self.reverse[action]
        else:
            return state
        return self.try_move(state, actual_action)
            
    def reset(self):
        for i in range(len(self.grid)):
            for j in range(len(self.grid[0])):
                if self.grid[i][j] == 'entry':
                    return (i, j)
    
wumpus_world_grid1 = Grid(grid1, actions, reverse)
wumpus_world_grid2 = Grid(grid2, actions, reverse)
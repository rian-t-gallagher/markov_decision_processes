# The grid representations are mirrored to the actual Wumpus World layout for easier indexing

actions = {
    'reverse': 0.15, 
    '^': 0.7,
    'v': 0.7,
    '<': 0.7,
    '>': 0.7,
    'stall': 0.15
    }

reverse = {
    '>': '<',
    '<': '>',
    '^': 'v',
    'v': '^'
}

grid1 = [
    ['entry', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ',' ', 'S', ' '],
    [' ', ' ', ' ', 'S', 'W', 'S'],
    [' ', ' ', ' ', ' ', 'S', ' '],
    [' ', ' ', ' ', ' ', 1800, ' '],
    [' ', ' ', ' ', ' ', ' ', ' '],
]

grid2 = [
    ['entry', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', 'S', -20],
    [20, ' ', ' ', 'S', 'W', 'S'],
    [-5, ' ', ' ', ' ', 'S', ' '],
    [' ', ' ', ' ', ' ', 1700, ' '],
    [' ', 10, ' ', ' ', ' ', ' '],
]

# 6x6 test grid
test_grid = [
    ['entry', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ', ' ', 100, ' '],
    [' ', ' ', ' ', ' ', ' ', ' '],
]

class Grid:
    def __init__(self, grid, actions, reverse):
        self.grid = grid
        self.actions = actions
        self.reverse = reverse
    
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
                    neighbors[(i, j)] = '>'
                elif i == x-1 and j == y:
                    neighbors[(i, j)] = '<'
                elif i == x and j == y+1:
                    neighbors[(i, j)] = '^'
                elif i == x and j == y-1:
                    neighbors[(i, j)] = 'v'
        neighbors[state] = 'stall'
        return neighbors
    
wumpus_world_grid1 = Grid(grid1, actions, reverse)
wumpus_world_grid2 = Grid(grid2, actions, reverse)
test_grid = Grid(test_grid, actions, reverse)
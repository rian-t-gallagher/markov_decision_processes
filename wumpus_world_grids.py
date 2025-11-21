# The grid representations are mirrored to the actual Wumpus World layout for easier indexing

actions = ['^', 'v', '<', '>']

reverse = {
    '>': '<',
    '<': '>',
    '^': 'v',
    'v': '^'
}

# grid1 = [
#     ['entry', ' ', ' ', ' ', ' ', ' '],
#     [' ', ' ', ' ',' ', 'S', ' '],
#     [' ', ' ', ' ', 'S', 'W', 'S'],
#     [' ', ' ', ' ', ' ', 'S', ' '],
#     [' ', ' ', ' ', ' ', 1800, ' '],
#     [' ', ' ', ' ', ' ', ' ', ' '],
# ]

grid1 = [
    [' ', ' ', ' ', ' ', ' ', ' '],
    [' ', ' ', ' ',' ', 1800, ' '],
    [' ', ' ', ' ', '', 'S', ' '],
    [' ', ' ', ' ', 'S', 'W', 'S'],
    [' ', ' ', ' ', ' ', 'S', ' '],
    ['entry', ' ', ' ', ' ', ' ', ' '],
]

# grid2 = [
#     ['entry', ' ', ' ', ' ', ' ', ' '],
#     [' ', ' ', ' ', ' ', 'S', -20],
#     [20, ' ', ' ', 'S', 'W', 'S'],
#     [-5, ' ', ' ', ' ', 'S', ' '],
#     [' ', ' ', ' ', ' ', 1700, ' '],
#     [' ', 10, ' ', ' ', ' ', ' '],
# ]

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
    
wumpus_world_grid1 = Grid(grid1, actions, reverse)
wumpus_world_grid2 = Grid(grid2, actions, reverse)
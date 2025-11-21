'''
This module implements the Value Iteration algorithm for solving Markov Decision Processes
'''

from wumpus_world_grids import reverse

class ValueIteration:
    def __init__(self, grid, actions, discount):
        self.grid = grid
        self.actions = actions
        self.discount = discount

    def initialize_utilities(self, grid):
        utilities = {}
        states = grid.get_all_states()
        for state in states:
            utilities[state] = 0.0
        return utilities

    def compute_rewards(self, grid):
        rewards = {}
        states = grid.get_all_states()
        for state in states:
            rewards[state] = grid.get_reward(*state)
        return rewards

    def probability(self, grid, state, action, next_state, action_to_get_to_next_state):
        INTENDED_ACTION_PROB = 0.7
        REVERSE_ACTION_PROB = 0.15
        STALL_PROB = 0.15
        if grid.is_wumpus(state):
            return 1.0 if state == next_state else 0.0
        if state == next_state:
            return STALL_PROB
        if action == action_to_get_to_next_state:
            return INTENDED_ACTION_PROB
        elif action == reverse[action_to_get_to_next_state]:
            return REVERSE_ACTION_PROB
        else:
            return 0
        
    def bellman_update(self, grid, actions, state, utilities):
        possible_next_states = grid.get_neighbor_states(state)
        max_utility = float('-inf')
        for action in actions:
            expected_utility = 0.0
            for possible_state, action_to_get_to_possible_state in possible_next_states.items():
                p = self.probability(grid, state, action, possible_state, action_to_get_to_possible_state)
                expected_utility += p * utilities[possible_state]
            max_utility = max(max_utility, expected_utility)
        return max_utility

    def value_iteration(self, time_horizon):
        states = self.grid.get_all_states()
        reward = self.compute_rewards(self.grid)
        utilities = self.initialize_utilities(self.grid)
        new_utilities = utilities.copy()
        for t in range(time_horizon):
            utilities = new_utilities.copy()
            for state in states:
                if self.grid.is_wumpus(state):
                    new_utilities[state] = reward[state]
                    continue
                max_utility = self.bellman_update(self.grid, self.actions, state, utilities)
                new_utilities[state] = reward[state] + self.discount * max_utility
        return new_utilities
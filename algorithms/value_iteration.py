'''
This module implements the Value Iteration algorithm for solving Markov Decision Processes
'''

from wumpus_world_grids import reverse

class ValueIteration:
    def __init__(self, grid, actions, discount, epsilon):
        self.grid = grid
        self.actions = actions
        self.discount = discount
        self.epsilon = epsilon

    def probability(self, grid, state, action, next_state, action_to_get_to_next_state):
        if grid.is_wumpus(state):
            return 1.0 if state == next_state else 0.0
        if state == next_state:
            return 0.15
        if action == action_to_get_to_next_state:
            return 0.7
        elif action == reverse[action_to_get_to_next_state]:
            return 0.15
        else:
            return 0
        
    def bellman_update(self, grid, actions, state, discount, utilities):
        possible_next_states = grid.get_neighbor_states(state)
        max_utility = 0
        for action in actions:
            expected_utility = 0
            for possible_state, action_to_get_to_possible_state in possible_next_states.items():
                q = self.probability(grid, state, action, possible_state, action_to_get_to_possible_state)
                expected_utility += q * utilities[possible_state]
            max_utility = max(max_utility, expected_utility)
        return max_utility

    def value_iteration(self, grid, actions, discount, epsilon, time_horizon):
        states = grid.get_all_states()
        reward = {state: grid.get_reward(*state) for state in states}
        utilities = {state: 0 for state in states}
        new_utilities = utilities.copy()
        for t in range(time_horizon):
            utilities = new_utilities.copy()
            delta = 0.0
            for state in states:
                if grid.is_wumpus(state):
                    new_utilities[state] = reward[state]
                    continue
                max_utility = self.bellman_update(grid, actions, state, discount, utilities)
                new_utilities[state] = reward[state] + discount * max_utility
            if abs(new_utilities[state] - utilities[state]) > delta:
                delta = abs(new_utilities[state] - utilities[state])
            # if delta < epsilon * (1 - discount) / discount:
            #     break
        return utilities
from policy_utils import extract_policy
from wumpus_world_grids import reverse

class PolicyIteration:
    def __init__(self, grid, actions, discount, epsilon):
        self.grid = grid
        self.actions = actions
        self.discount = discount
        self.epsilon = epsilon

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

    def initialize_policy(self, grid):
        policy = {}
        states = grid.get_all_states()
        for state in states:
            policy[state] = self.actions[0]
        return policy
    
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
    
    def converge(self, policy1, policy2):
        for state in policy1.keys():
            if policy1[state] != policy2[state]:
                return False
        return True

    def policy_evaluation(self, policy, utilities, states, grid, reward, epsilon, discount):
        delta = float('inf')
        while delta >= epsilon * (1 - discount) / discount:
            new_utilities = utilities.copy()
            delta = 0.0
            for state in states:
                if grid.is_wumpus(state):
                    new_utilities[state] = reward[state]
                    continue
                new_utilities[state] = reward[state]
                neighbor_states = grid.get_neighbor_states(state).keys()
                expected_utility = 0.0
                for next_state in neighbor_states:
                    action_to_get_to_next_state = grid.get_neighbor_states(state)[next_state]
                    p = self.probability(grid, state, policy[state], next_state, action_to_get_to_next_state)
                    expected_utility += p * utilities[next_state]
                new_utilities[state] += discount * expected_utility
            delta = max(abs(new_utilities[state] - utilities[state]) for state in states)
            utilities = new_utilities.copy()
        return utilities


    def policy_iteration(self, time_horizon):
        policy = self.initialize_policy(self.grid)
        utilities = self.initialize_utilities(self.grid)
        states = utilities.keys()
        reward = self.compute_rewards(self.grid)
        for t in range(time_horizon):
            utilities = self.policy_evaluation(policy, utilities, states, self.grid, reward, self.epsilon, self.discount)
            new_policy = extract_policy(self.grid, utilities, self.actions, self.probability)
            if self.converge(policy, new_policy):
                break
            policy = new_policy
        return policy, utilities
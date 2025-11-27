import random

class EpsilonGreedyQLearning:
    def __init__(self, grid, actions, learning_rate, discount, epsilon, episodes, max_steps):
        self.grid = grid
        self.actions = actions
        self.learning_rate = learning_rate
        self.discount = discount
        self.epsilon = epsilon
        self.episodes = episodes
        self.max_steps = max_steps

    def initialize_q_values(self, grid):
        q_values = {}
        states = grid.get_all_states()
        for state in states:
            q_values[state] = {}
            for action in self.actions:
                q_values[state][action] = 0
        return q_values
    
    def select_action(self, q_values, state, epsilon):
        n = random.random()
        if n < epsilon:
            return random.choice(self.actions)
        else:
            best_action = self.actions[0]
            max_q = q_values[state][best_action]
            for action in self.actions:
                if q_values[state][action] > max_q:
                    max_q = q_values[state][action]
                    best_action = action
            return best_action

    def compute_rewards(self, grid):
        rewards = {}
        states = grid.get_all_states()
        for state in states:
            rewards[state] = grid.get_reward(*state)
        return rewards

    def epsilon_greedy_q_learning(self):
        reward = self.compute_rewards(self.grid)
        q_values = self.initialize_q_values(self.grid)
        for episode in range(self.episodes):
            state = self.grid.reset()
            self.steps = 0
            while True:
                if self.grid.is_wumpus(state):
                    break
                A = self.select_action(q_values, state, self.epsilon)
                next_state = self.grid.take_step(state, A)
                reward_next = reward[next_state]
                if self.grid.is_wumpus(next_state):
                    future_value = 0
                else:
                    max_q = float('-inf')
                    for action in self.actions:
                        max_q = max(max_q, q_values[next_state][action])
                    future_value = max_q
                q_values[state][A] += self.learning_rate * (reward_next + self.discount * future_value - q_values[state][A])
                state = next_state
                self.steps +=1
                if self.steps >= self.max_steps:
                    break
        return q_values
    
    def get_q_value(self, q_values, state, action):
        return q_values[state][action]
    
    def get_policy(self, q_values):
        policy = {}
        for state in q_values:
            if not self.grid.is_wumpus(state):
                max_q = float('-inf')
                best_action = self.actions[0]
                for action in self.actions:
                    q = self.get_q_value(q_values, state, action)
                    if q > max_q:
                        max_q = q
                        best_action = action
                policy[state] = best_action
        return policy
    
    def q_values_to_utilities(self, q_values):
        utilities = {}
        for state in q_values:
            if not self.grid.is_wumpus(state):
                utilities[state] = max(q_values[state][action] for action in self.actions)
            else:
                utilities[state] = 0
        return utilities
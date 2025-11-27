import algorithms.value_iteration as vi
import wumpus_world_grids as wwg
import policy_utils as pu
import algorithms.policy_iteration as pi
import algorithms.epsilon_greedy_q_learning as egql

# # Test Grid 1 with Value Iteration
# print("=== GRID 1 VALUE ITERATION ===")
# value_iteration_agent1 = vi.ValueIteration(
#     grid=wwg.wumpus_world_grid1,
#     actions=wwg.actions,
#     discount=0.95,
# )

# utilities1 = value_iteration_agent1.value_iteration(time_horizon=100)
# vi_policy1 = pu.extract_policy(wwg.wumpus_world_grid1, utilities1, wwg.actions, value_iteration_agent1.probability)
# pu.visualize_utilities(wwg.wumpus_world_grid1, utilities1)
# pu.visualize_policy(wwg.wumpus_world_grid1, vi_policy1)

# # Test Grid 2 with Value Iteration
# print("=== GRID 2 VALUE ITERATION ===")
# value_iteration_agent2 = vi.ValueIteration(
#     grid=wwg.wumpus_world_grid2,
#     actions=wwg.actions,
#     discount=0.95,
# )

# utilities2 = value_iteration_agent2.value_iteration(time_horizon=100)
# vi_policy2 = pu.extract_policy(wwg.wumpus_world_grid2, utilities2, wwg.actions, value_iteration_agent2.probability)
# pu.visualize_utilities(wwg.wumpus_world_grid2, utilities2)
# pu.visualize_policy(wwg.wumpus_world_grid2, vi_policy2)

# # Test Grid 1 with Policy Iteration
# print("=== GRID 1 POLICY ITERATION ===")
# policy_iteration_agent1 = pi.PolicyIteration(
#     grid=wwg.wumpus_world_grid1,
#     actions=wwg.actions,
#     discount=0.95,
#     epsilon=0.01
# )

# pi_policy1, pi_utilities1 = policy_iteration_agent1.policy_iteration(time_horizon=100)
# pu.visualize_utilities(wwg.wumpus_world_grid1, pi_utilities1)
# pu.visualize_policy(wwg.wumpus_world_grid1, pi_policy1)

# # Test Grid 2 with Policy Iteration
# print("=== GRID 2 POLICY ITERATION ===")
# policy_iteration_agent2 = pi.PolicyIteration(
#     grid=wwg.wumpus_world_grid2,
#     actions=wwg.actions,
#     discount=0.95,
#     epsilon=0.01
# )

# pi_policy2, pi_utilities2 = policy_iteration_agent2.policy_iteration(time_horizon=100)
# pu.visualize_utilities(wwg.wumpus_world_grid2, pi_utilities2)
# pu.visualize_policy(wwg.wumpus_world_grid2, pi_policy2)

# Test Grid 1 with Epsilon-Greedy Q-Learning
print("=== GRID 1 EPSILON-GREEDY Q-LEARNING ===")
epsilon_greedy_q_learning_agent1 = egql.EpsilonGreedyQLearning(
    grid=wwg.wumpus_world_grid1,
    actions=wwg.actions,
    learning_rate=0.1,
    discount=0.9,
    epsilon=0.1,
    episodes=2000,
    max_steps=100
)

q_values1 = epsilon_greedy_q_learning_agent1.epsilon_greedy_q_learning()
policy1 = epsilon_greedy_q_learning_agent1.get_policy(q_values1)
utilities1 = epsilon_greedy_q_learning_agent1.q_values_to_utilities(q_values1)
pu.visualize_utilities(wwg.wumpus_world_grid1, utilities1)
pu.visualize_policy(wwg.wumpus_world_grid1, policy1)

# Test Grid 2 with Epsilon-Greedy Q-Learning
print("=== GRID 2 EPSILON-GREEDY Q-LEARNING ===")
epsilon_greedy_q_learning_agent2 = egql.EpsilonGreedyQLearning(
    grid=wwg.wumpus_world_grid2,
    actions=wwg.actions,
    learning_rate=0.1,
    discount=0.9,
    epsilon=0.1,
    episodes=2000,
    max_steps=100
) 

q_values2 = epsilon_greedy_q_learning_agent2.epsilon_greedy_q_learning()
policy2 = epsilon_greedy_q_learning_agent2.get_policy(q_values2)
utilities2 = epsilon_greedy_q_learning_agent2.q_values_to_utilities(q_values2)
pu.visualize_utilities(wwg.wumpus_world_grid2, utilities2)
pu.visualize_policy(wwg.wumpus_world_grid2, policy2)
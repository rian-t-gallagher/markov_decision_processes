import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to prevent popups
import algorithms.value_iteration as vi
import wumpus_world_grids as wwg
import policy_utils as pu
import algorithms.policy_iteration as pi
import algorithms.epsilon_greedy_q_learning as egql
import os

# Create results directory structure
os.makedirs('results/value_iteration', exist_ok=True)
os.makedirs('results/policy_iteration', exist_ok=True)
os.makedirs('results/q_learning', exist_ok=True)

# Test Grid 1 with Value Iteration
print("=== GRID 1 VALUE ITERATION ===")
value_iteration_agent1 = vi.ValueIteration(
    grid=wwg.wumpus_world_grid1,
    actions=wwg.actions,
    discount=0.95,
)

utilities1 = value_iteration_agent1.value_iteration(time_horizon=100)
vi_policy1 = pu.extract_policy(wwg.wumpus_world_grid1, utilities1, wwg.actions, value_iteration_agent1.probability)
pu.visualize_utilities(wwg.wumpus_world_grid1, utilities1, 'results/value_iteration/grid1_utilities.png')
pu.visualize_policy(wwg.wumpus_world_grid1, vi_policy1, 'results/value_iteration/grid1_policy.png')

# Test Grid 2 with Value Iteration
print("=== GRID 2 VALUE ITERATION ===")
value_iteration_agent2 = vi.ValueIteration(
    grid=wwg.wumpus_world_grid2,
    actions=wwg.actions,
    discount=0.95,
)

utilities2 = value_iteration_agent2.value_iteration(time_horizon=100)
vi_policy2 = pu.extract_policy(wwg.wumpus_world_grid2, utilities2, wwg.actions, value_iteration_agent2.probability)
pu.visualize_utilities(wwg.wumpus_world_grid2, utilities2, 'results/value_iteration/grid2_utilities.png')
pu.visualize_policy(wwg.wumpus_world_grid2, vi_policy2, 'results/value_iteration/grid2_policy.png')

# Test Grid 1 with Policy Iteration
print("=== GRID 1 POLICY ITERATION ===")
policy_iteration_agent1 = pi.PolicyIteration(
    grid=wwg.wumpus_world_grid1,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01
)

pi_policy1, pi_utilities1 = policy_iteration_agent1.policy_iteration(time_horizon=100)
pu.visualize_utilities(wwg.wumpus_world_grid1, pi_utilities1, 'results/policy_iteration/grid1_utilities.png')
pu.visualize_policy(wwg.wumpus_world_grid1, pi_policy1, 'results/policy_iteration/grid1_policy.png')

# Test Grid 2 with Policy Iteration
print("=== GRID 2 POLICY ITERATION ===")
policy_iteration_agent2 = pi.PolicyIteration(
    grid=wwg.wumpus_world_grid2,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01
)

pi_policy2, pi_utilities2 = policy_iteration_agent2.policy_iteration(time_horizon=100)
pu.visualize_utilities(wwg.wumpus_world_grid2, pi_utilities2, 'results/policy_iteration/grid2_utilities.png')
pu.visualize_policy(wwg.wumpus_world_grid2, pi_policy2, 'results/policy_iteration/grid2_policy.png')

# Test Epsilon-Greedy Q-Learning (5 runs for each grid)
for run in range(1, 6):
    print(f"=== Q-LEARNING RUN {run} ===")
    
    # Grid 1
    print(f"Running Grid 1, Run {run}")
    epsilon_greedy_q_learning_agent1 = egql.EpsilonGreedyQLearning(
        grid=wwg.wumpus_world_grid1,
        actions=wwg.actions,
        learning_rate=0.5,
        discount=0.98,
        epsilon=0.5,
        episodes=2000,
        max_steps=100
    )
    
    q_values1 = epsilon_greedy_q_learning_agent1.epsilon_greedy_q_learning()
    policy1 = epsilon_greedy_q_learning_agent1.get_policy(q_values1)
    utilities1_ql = epsilon_greedy_q_learning_agent1.q_values_to_utilities(q_values1)
    pu.visualize_utilities(wwg.wumpus_world_grid1, utilities1_ql, f'results/q_learning/grid1_run{run}_utilities.png')
    pu.visualize_policy(wwg.wumpus_world_grid1, policy1, f'results/q_learning/grid1_run{run}_policy.png')
    
    # Grid 2
    print(f"Running Grid 2, Run {run}")
    epsilon_greedy_q_learning_agent2 = egql.EpsilonGreedyQLearning(
        grid=wwg.wumpus_world_grid2,
        actions=wwg.actions,
        learning_rate=0.5,
        discount=0.98,
        epsilon=0.5,
        episodes=2000,
        max_steps=100
    )
    
    q_values2 = epsilon_greedy_q_learning_agent2.epsilon_greedy_q_learning()
    policy2 = epsilon_greedy_q_learning_agent2.get_policy(q_values2)
    utilities2_ql = epsilon_greedy_q_learning_agent2.q_values_to_utilities(q_values2)
    pu.visualize_utilities(wwg.wumpus_world_grid2, utilities2_ql, f'results/q_learning/grid2_run{run}_utilities.png')
    pu.visualize_policy(wwg.wumpus_world_grid2, policy2, f'results/q_learning/grid2_run{run}_policy.png')

print("\nAll experiments completed! Check the results/ directory for visualizations.")
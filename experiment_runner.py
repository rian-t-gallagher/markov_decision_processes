import algorithms.value_iteration as vi
import wumpus_world_grids as wwg
import policy_utils as pu

# Test Grid 1
print("=== GRID 1 RESULTS ===")
value_iteration_agent1 = vi.ValueIteration(
    grid=wwg.wumpus_world_grid1,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01,
)

utilities1 = value_iteration_agent1.value_iteration(
    grid=wwg.wumpus_world_grid1,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01,
    time_horizon=100
)

policy1 = pu.extract_policy(wwg.wumpus_world_grid1, utilities1, wwg.actions, value_iteration_agent1.probability)
pu.visualize_utilities(wwg.wumpus_world_grid1, utilities1)
pu.visualize_policy(wwg.wumpus_world_grid1, policy1)

print("\n=== GRID 2 RESULTS ===")
# Test Grid 2
value_iteration_agent2 = vi.ValueIteration(
    grid=wwg.wumpus_world_grid2,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01,
)

utilities2 = value_iteration_agent2.value_iteration(
    grid=wwg.wumpus_world_grid2,
    actions=wwg.actions,
    discount=0.95,
    epsilon=0.01,
    time_horizon=100
)

policy2 = pu.extract_policy(wwg.wumpus_world_grid2, utilities2, wwg.actions, value_iteration_agent2.probability)
pu.visualize_utilities(wwg.wumpus_world_grid2, utilities2)
pu.visualize_policy(wwg.wumpus_world_grid2, policy2)
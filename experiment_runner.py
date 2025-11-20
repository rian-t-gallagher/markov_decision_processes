import algorithms.value_iteration as vi
import wumpus_world_grids as wwg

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

for state, utility in utilities1.items():
    print(f"State: {state}, Utility: {utility}")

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

for state, utility in utilities2.items():
    print(f"State: {state}, Utility: {utility}")

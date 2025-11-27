from wumpus_world_grids import reverse
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.colors as colors

def extract_policy(grid, utilities, actions, probability_function):
    # π* = argmax_a Σ P(s'|s,a) * U(s')
    optimal_policy = {}
    states = utilities.keys()
    for state in states:
        best_action = None
        best_utility = float('-inf')
        for action in actions:
            expected_utility = 0.0
            for next_state in grid.get_neighbor_states(state).keys():
                action_to_get_to_next_state = grid.get_neighbor_states(state)[next_state]
                p = probability_function(grid, state, action, next_state, action_to_get_to_next_state)
                expected_utility += p * utilities[next_state]
            if expected_utility > best_utility:
                best_utility = expected_utility
                best_action = action
        optimal_policy[state] = best_action
    return optimal_policy

def visualize_policy(grid, policy, filename=None):
    plt.figure(figsize=(10, 10))
    grid_size = grid.get_size()
    
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            grid_row = grid_size[0] - 1 - i
            state = (grid_row, j)
            cell_content = grid.get_state(grid_row, j)
            
            if cell_content == 'W':
                color = 'red'
            elif cell_content == 'S':
                color = 'lightgreen'
            elif isinstance(cell_content, int) and cell_content > 0:
                color = 'gold'
            elif isinstance(cell_content, int) and cell_content < 0:
                color = 'orange'
            else:
                color = 'white'
                
            rect = Rectangle((j, i), 1, 1, 
                            facecolor=color, alpha=0.7, edgecolor='black', linewidth=1)
            plt.gca().add_patch(rect)
    
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            grid_row = grid_size[0] - 1 - i
            state = (grid_row, j)
            cell_content = grid.get_state(grid_row, j)
            action = policy.get(state, None)
            
            if cell_content == 'W':
                plt.text(j + 0.5, i + 0.5, 'W', 
                        ha='center', va='center', fontsize=16, fontweight='bold', color='white')
            elif isinstance(cell_content, int) and cell_content > 0:
                plt.text(j + 0.5, i + 0.5, str(cell_content), 
                        ha='center', va='center', fontsize=12, fontweight='bold', color='darkred')
            elif isinstance(cell_content, int) and cell_content < 0:
                plt.text(j + 0.5, i + 0.5, str(cell_content), 
                        ha='center', va='center', fontsize=12, fontweight='bold', color='darkred')
            elif cell_content == 'entry':
                plt.text(j + 0.5, i + 0.5, 'ENTRY', 
                        ha='center', va='center', fontsize=10, fontweight='bold', color='blue')
            
            if action and cell_content != 'W' and not isinstance(cell_content, int):
                if action == '>':
                    dx, dy = 0.3, 0
                elif action == '<':
                    dx, dy = -0.3, 0
                elif action == '^':
                    dx, dy = 0, 0.3
                elif action == 'v':
                    dx, dy = 0, -0.3
                else:
                    dx, dy = 0, 0
                
                plt.arrow(j + 0.5, i + 0.5, dx, dy,
                          head_width=0.08, head_length=0.08, fc='blue', ec='blue', linewidth=2)
    
    plt.xlim(0, grid_size[1])
    plt.ylim(0, grid_size[0])
    
    plt.xticks(np.arange(0.5, grid_size[1] + 0.5, 1), np.arange(0, grid_size[1], 1))
    plt.yticks(np.arange(0.5, grid_size[0] + 0.5, 1), np.arange(0, grid_size[0], 1))
    
    plt.xlabel('X (Column)')
    plt.ylabel('Y (Row)')
    plt.title('Optimal Policy Visualization')
    plt.grid(True, alpha=0.3)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Policy visualization saved as {filename}")
        plt.close()  # Free memory
    else:
        plt.show()

def visualize_utilities(grid, utilities, filename=None):
    plt.figure(figsize=(12, 10))
    grid_size = grid.get_size()
    
    utility_grid = np.zeros((grid_size[0], grid_size[1]))
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            grid_row = grid_size[0] - 1 - i
            state = (grid_row, j)
            utility_grid[i][j] = utilities.get(state, 0)
    
    im = plt.imshow(utility_grid, cmap='RdYlBu_r', aspect='equal', origin='lower')
    
    cbar = plt.colorbar(im)
    cbar.set_label('Utility Value', rotation=270, labelpad=20)
    
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            grid_row = grid_size[0] - 1 - i
            state = (grid_row, j)
            cell_content = grid.get_state(grid_row, j)
            utility_val = utilities.get(state, 0)
            
            if abs(utility_val) > 1000:
                text = f'{utility_val:.0f}'
            elif abs(utility_val) > 10:
                text = f'{utility_val:.1f}'
            else:
                text = f'{utility_val:.2f}'
            
            if utility_val > np.mean(list(utilities.values())):
                text_color = 'black'
            else:
                text_color = 'white'
            
            plt.text(j, i, text, ha='center', va='center', 
                    fontsize=10, fontweight='bold', color=text_color)
            
            if cell_content == 'W':
                plt.text(j, i-0.3, 'W', ha='center', va='center', 
                        fontsize=14, fontweight='bold', color='white', 
                        bbox=dict(boxstyle="round,pad=0.1", facecolor='red', alpha=0.8))
            elif cell_content == 'S':
                plt.text(j+0.3, i+0.3, 'S', ha='center', va='center', 
                        fontsize=8, fontweight='bold', color='green')
            elif isinstance(cell_content, int):
                plt.text(j, i+0.3, f'R:{cell_content}', ha='center', va='center', 
                        fontsize=8, fontweight='bold', color='purple')
            elif cell_content == 'entry':
                plt.text(j+0.3, i-0.3, 'START', ha='center', va='center', 
                        fontsize=8, fontweight='bold', color='blue')
    
    plt.xlim(-0.5, grid_size[1] - 0.5)
    plt.ylim(-0.5, grid_size[0] - 0.5)
    
    plt.xticks(np.arange(0, grid_size[1], 1), np.arange(0, grid_size[1], 1))
    plt.yticks(np.arange(0, grid_size[0], 1), np.arange(0, grid_size[0], 1))
    
    plt.xlabel('X (Column)')
    plt.ylabel('Y (Row)')
    plt.title('Utility Values Heatmap')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Utilities visualization saved as {filename}")
        plt.close()  # Free memory
    else:
        plt.show()
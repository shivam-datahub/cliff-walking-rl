# cliff-walking-rl
Q-Learning vs SARSA from scratch on CliffWalking. Topics: reinforcement-learning, q-learning, sarsa, python.

# Cliff Walking: Q-Learning vs SARSA

Two classic temporal-difference algorithms, written from scratch with NumPy, learning to cross a 4x12 grid without falling off a cliff.

## Problem
- 48 states, 4 actions (up, right, down, left)
- Every step: -1. Falling off the cliff: -100 and back to the start
- Goal: reach the bottom-right cell with the highest total reward

## Algorithms

| | Update target | Type |
|---|---|---|
| Q-Learning | `r + γ · max Q(s', a')` | Off-policy |
| SARSA | `r + γ · Q(s', a')`, where `a'` is the action actually taken | On-policy |

Hyperparameters: α = 0.5, γ = 0.99, ε = 0.1, 500 episodes.

## Results (100 seeds)

![Training reward](comparison.png)

| | Q-Learning | SARSA |
|---|---|---|
| Mean training reward, last 100 episodes | -49.0 | -26.1 |
| Greedy policy reaches the goal | 100/100 seeds | 81/100 seeds |
| Greedy path length when it reaches the goal | 13 steps | 17 steps (78 seeds), 19 steps (3 seeds) |

- **Q-Learning** learns the shortest path, right along the cliff edge. With ε-greedy exploration it sometimes falls, so its training reward is lower.
- **SARSA** accounts for its own exploration and prefers a safer, longer path, so it earns more during training.
- With a constant α = 0.5, SARSA's final greedy policy did not reach the goal within 200 steps in 19 of 100 seeds. Trying a smaller or decaying α is a natural next step.

## Run

```bash
pip install -r requirements.txt
python compare.py            # saves the plot and prints the results
jupyter notebook notebooks/  # Gymnasium versions with live rendering
```

`compare.py` re-implements the CliffWalking rules in NumPy so that many seeds run without rendering. The notebooks use Gymnasium's `CliffWalking-v1`.


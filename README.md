# 🐦 Flappy Bird — Deep Q-Network (DQN) Reinforcement Learning Agent

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-flappy--bird-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> An autonomous agent trained to play **Flappy Bird** using a custom-built **Deep Q-Network (DQN)** with Experience Replay and a Target Network — implemented from scratch in PyTorch.

---

## 📌 Project Overview

This project applies **Deep Reinforcement Learning** to teach an AI agent how to play Flappy Bird purely through trial and error — no hand-coded rules, no supervised labels. The agent learns an optimal policy by interacting with the environment, receiving rewards, and iteratively improving its Q-value estimates via neural network training.

The implementation covers all core DQN components as described in the seminal DeepMind paper *"Human-level control through deep reinforcement learning"* (Mnih et al., 2015):

- **Policy Network** + **Target Network** (dual-network architecture)
- **Experience Replay** memory buffer
- **Epsilon-greedy** exploration strategy with exponential decay
- **YAML-based** hyperparameter management
- **TensorBoard** training logging

---

## 🧠 Reinforcement Learning Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     DQN Agent Loop                       │
│                                                          │
│  State (s)  ──►  Policy DQN  ──►  Action (a)             │
│                                       │                  │
│                               Flappy Bird Env            │
│                                       │                  │
│             ◄── Reward (r) + Next State (s')             │
│                       │                                  │
│              Experience Replay Buffer                    │
│                       │                                  │
│              Sample Mini-batch                           │
│                       │                                  │
│  Target Q  ◄──  Target DQN  (synced every N steps)       │
│      │                                                   │
│  MSE Loss  ──►  Backprop  ──►  Update Policy DQN         │
└──────────────────────────────────────────────────────────┘
```

### Key Concepts

| Component | Description |
|---|---|
| **Policy Network** | Neural network that maps states → Q-values for each action |
| **Target Network** | Frozen copy of policy network; provides stable training targets |
| **Experience Replay** | Stores `(s, a, s', r, done)` tuples; breaks temporal correlations |
| **Epsilon-Greedy** | Balances exploration vs. exploitation; epsilon decays over time |
| **Bellman Equation** | `Q(s,a) = r + γ * max Q(s',a')` — used to compute target Q-values |

---

## 🗂️ Project Structure

```
Flappy-Bird-Project_DQN_RL/
│
├── agent.py               # Core DQN agent: training loop, epsilon decay, model saving
├── dqn.py                 # Neural network architecture (2-layer MLP)
├── experience_replay.py   # Replay memory buffer implementation
├── game_flappy_bird.py    # Game environment wrapper
├── parameters.yaml        # Hyperparameter configurations (multiple param sets)
│
├── runs/                  # Training logs and saved model checkpoints (.pt, .log)
└── __pycache__/           # Python bytecode cache
```

---

## 🔧 Neural Network Architecture

The Q-Network (`dqn.py`) is a **fully-connected Multi-Layer Perceptron (MLP)**:

```
Input Layer   →  12 neurons  (state observations from FlappyBird-v0)
Hidden Layer  →  256 neurons (ReLU activation)
Output Layer  →  2 neurons   (Q-values for: [do nothing, flap])
```

```python
nn.Sequential(
    nn.Linear(state_dim, hidden_dim),   # 12 → 256
    nn.ReLU(),
    nn.Linear(hidden_dim, action_dim)   # 256 → 2
)
```

---

## ⚙️ Hyperparameters

All hyperparameters are managed via `parameters.yaml`, supporting multiple named experiment configurations:

| Parameter | Description |
|---|---|
| `alpha` | Learning rate for Adam optimizer |
| `gamma` | Discount factor for future rewards |
| `epsilon_init` | Starting epsilon for exploration |
| `epsilon_min` | Minimum epsilon after decay |
| `epsilon_decay` | Multiplicative decay factor per episode |
| `replay_memory_size` | Capacity of the experience replay buffer |
| `mini_batch_size` | Number of samples per training step |
| `network_sync_rate` | Steps between policy → target network sync |
| `reward_threshold` | Max reward per episode before termination |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Prakhar-garg12/Flappy-Bird-Project_DQN_RL.git
cd Flappy-Bird-Project_DQN_RL

# 2. Install dependencies
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```

### Training the Agent

```bash
python agent.py <param_set_name> --train
```

Example:
```bash
python agent.py default --train
```

- Model checkpoints are saved to `runs/<param_set>.pt`
- Training logs are saved to `runs/<param_set>.log`

### Running the Trained Agent (Inference)

```bash
python agent.py <param_set_name>
```

This loads the saved model and renders the agent playing Flappy Bird in real time.

---

## 📊 Training Workflow

1. Agent initializes **Policy DQN** and **Target DQN** with identical random weights.
2. At each step, agent selects an action via **epsilon-greedy** policy.
3. Transition `(state, action, next_state, reward, done)` is stored in **Replay Memory**.
4. Once memory exceeds `mini_batch_size`, a random mini-batch is sampled.
5. **Target Q-values** are computed using the frozen Target Network:
   `target_Q = r + (1 - done) * γ * max(Target_DQN(s'))`
6. **MSE Loss** is computed between predicted and target Q-values and backpropagated through the Policy Network.
7. Every `network_sync_rate` steps, Policy Network weights are copied to Target Network.
8. Epsilon is decayed after each episode to shift from exploration → exploitation.
9. Best-performing models are auto-saved when a new reward record is achieved.

---

## 🛠️ Technologies Used

- **Python** — Core language
- **PyTorch** — Neural network training and GPU acceleration
- **Gymnasium** — RL environment interface
- **flappy-bird-gymnasium** — Flappy Bird environment with observation space
- **PyYAML** — Hyperparameter configuration management

---

## 📈 Results & Observations

- The agent starts with random gameplay and progressively learns to navigate pipes.
- Epsilon decay ensures the agent shifts from random exploration to learned exploitation.
- The dual-network (policy + target) setup provides stable training by decoupling action selection from target computation.
- Model checkpoints are saved automatically whenever a new best episode reward is achieved.

---

## 🔬 Key Learning Outcomes

- Implemented a full DQN pipeline from scratch without relying on high-level RL libraries.
- Applied the **Bellman optimality equation** in a neural network training context.
- Demonstrated practical understanding of the **exploration-exploitation tradeoff**.
- Used **Experience Replay** to improve sample efficiency and break temporal correlations.
- Designed a modular codebase with clean separation of concerns across agent, network, and memory components.

---

## 📚 References

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533.
- [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium)
- [OpenAI Gymnasium](https://gymnasium.farama.org/)

---

## 👤 Author

**Prakhar Garg**
- GitHub: [@Prakhar-garg12](https://github.com/Prakhar-garg12)

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

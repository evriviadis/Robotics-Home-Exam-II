# Robotics Final Exam Study Guide

> [!IMPORTANT]
> **Exam Logistics**
> - **Date & Time:** Wednesday 10/6/2026, 9:00 AM - 12:00 PM
> - **Location:** Lab 105
> - **Rules:** No Internet access. Open notes (electronic or written). 
> - **Format:** 1-hour Multiple Choice Quiz + Jupyter Notebook coding implementation.

---

## Part A: Multiple Choice Quiz Preparation (Concepts & Theory)

The multiple-choice section will focus on the theoretical foundations, differences, and practical behaviors of the four RL algorithms you studied.

### 1. Algorithm Overview
*   **REINFORCE (Policy Gradient Baseline)**
    *   **Type:** On-policy, Model-free, Policy Gradient.
    *   **Core Idea:** Directly optimizes a stochastic policy $\pi_\theta(a|s)$ using Monte Carlo returns.
    *   **Pros/Cons:** Zero bias but very **high variance** in gradient estimates. Uses a baseline ($\bar{r}$) to mitigate variance. Poor sample efficiency because it requires full trajectories before updating.
*   **DQN (Deep Q-Network)**
    *   **Type:** Off-policy, Model-free, Value-based.
    *   **Core Idea:** Learns a Q-value function $Q(s, a)$ and minimizes the Mean Squared Error of the Bellman equation.
    *   **Key Components:** 
        *   **Experience Replay:** Breaks temporal correlations and allows data reuse.
        *   **Target Network:** Updated via Polyak averaging ($\tau$) to stabilize training.
        *   **Double DQN:** Prevents Q-value overestimation bias.
*   **PPO (Proximal Policy Optimization)**
    *   **Type:** On-policy, Model-free, Actor-Critic.
    *   **Core Idea:** Balances sample efficiency and stability by optimizing a **clipped surrogate objective** (prevents destructively large policy updates).
    *   **Key Components:** Uses Generalized Advantage Estimation (GAE) to balance variance and bias. High sample efficiency and very stable.
*   **Dyna-Q**
    *   **Type:** Off-policy, Model-based, Tabular.
    *   **Core Idea:** Combines real-world learning (Q-learning) with simulated planning.
    *   **Key Components:** Discretizes the continuous state space. Learns a deterministic transition model. Executes a planning loop sampling past transitions. **Dyna-Q+** adds an exploration bonus.

### 2. Algorithm Comparison Table
> [!TIP]
> Memorize this table or have it easily accessible. It is highly likely to be the basis for many multiple-choice questions.

| Property | REINFORCE | DQN | PPO | Dyna-Q |
| :--- | :--- | :--- | :--- | :--- |
| **What it learns** | $\pi(a\|s)$ | $Q(s,a)$ | $\pi(a\|s) + V(s)$ | $Q(s,a)$ + Model |
| **On/Off-policy** | On | Off | On | Off (planning) |
| **Function approx.** | Neural Network | Neural Network | Neural Network | Tabular (Bins) |
| **Replay buffer** | No | Yes | No | Model |
| **Gradient variance**| High | Low | Low (GAE) | N/A (tabular) |
| **Data reuse** | $1\times$ | Many$\times$ | $4\times$ | $20\times$ (planning) |
| **Exploration** | Stochastic $\pi$ | $\varepsilon$-greedy | Entropy bonus | $\varepsilon$-greedy + bonus |

### 3. Key Analysis Concepts
*   **Variance-Bias Trade-off:** **REINFORCE** has high variance/zero bias. **DQN** has low variance/high bias (due to bootstrapping). **PPO** hits the sweet spot with GAE reducing variance while introducing manageable bias.
*   **Continuous vs. Discrete Spaces:** **Dyna-Q** failed in your environment due to **state aliasing**—discretizing a continuous 3D space into bins destroys critical proximity information, making it get stuck on the obstacle. Neural Networks (PPO, DQN, REINFORCE) handle continuous approximations much better.
*   **Exploration:** PPO's stochastic policy with an explicit entropy bonus is much smoother and more robust for continuous physical domains than the jerky $\varepsilon$-greedy mechanisms of DQN/Dyna-Q.

---

## Part B: Jupyter Notebook Preparation (Implementation)

The second part involves completing scripts in a Jupyter Notebook to implement these algorithms for a Pioneer 3-DX simulation. You will likely be asked to fill in the core mathematical updates.

### 1. REINFORCE Equations
Be prepared to implement the loss function and return calculations:
*   **Returns Calculation:** $G_t = \sum_{k=t}^{T-1}\gamma^{k-t}\,r_k$
*   **Loss Function:** $\mathcal{L}(\theta) = -\sum_{t=0}^{T-1}(G_t - \bar{r})\,\log\pi_\theta(a_t \mid s_t)$

### 2. DQN Equations
Focus on the experience replay sampling and the Bellman error:
*   **Bellman MSE Loss:** $\mathcal{L}(\theta) = \mathbb{E}\!\left[\bigl(r + \gamma \max_{a'} Q_{\theta^-}(s', a') - Q_\theta(s, a)\bigr)^2\right]$
*   **Double DQN Target:** $Y = r + \gamma Q_{\theta^-}(s', \arg\max_{a} Q_\theta(s', a))$

### 3. PPO Equations
You will likely need to implement the clipped objective or GAE:
*   **Clipped Objective:** $L^{\text{clip}} = \mathbb{E}_t\!\left[\min\!\bigl(r_t(\theta)\,\hat{A}_t,\;\text{clip}(r_t(\theta),\, 1{-}\varepsilon,\, 1{+}\varepsilon)\,\hat{A}_t\bigr)\right]$
*   where $r_t(\theta)$ is the probability ratio $\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$

### 4. Dyna-Q Equations
Focus on the tabular update and the planning loop bonus:
*   **Q-Learning Update:** $Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma \max_{a'} Q(s', a') - Q(s,a)\bigr]$
*   **Dyna-Q+ Bonus:** $r_{\text{planning}} = r + \kappa \sqrt{\tau}$ (where $\tau$ is the time since the transition was last tried).

---

## 🚀 Efficient Study Strategy

1.  **Print/Save this Guide:** Since the exam is open notes but without internet, save this document locally or print it out.
2.  **Review your Source Code:** Go into the `controllers/` folder and look at the actual `.py` or notebook files you wrote for Home Exam II. Identify exactly where the equations listed above are implemented in code (e.g., PyTorch loss functions, numpy array updates). Copy those specific code snippets into your notes.
3.  **Focus on the "Why":** The multiple-choice questions won't just ask "What is PPO?", they will ask "Why did PPO outperform Dyna-Q in this specific obstacle-avoidance environment?" (Answer: Continuous function approximation vs. state aliasing).
4.  **Prepare a Code Cheat Sheet:** Create a single text file or document containing the core `update()` or `train_step()` functions for all 4 algorithms so you can quickly copy-paste or reference them during the Jupyter Notebook section.

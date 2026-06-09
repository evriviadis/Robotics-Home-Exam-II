# RL Algorithms Code Cheat Sheet

> [!TIP]
> This cheat sheet contains the core mathematical updates and training steps for the 4 Reinforcement Learning algorithms you implemented in PyTorch and NumPy. Use this as a quick reference during the Jupyter Notebook portion of your exam.

---

## 1. REINFORCE (Policy Gradient)

### `compute_returns`
Calculates the discounted returns $G_t$ and applies a baseline subtraction to reduce variance.

```python
    def compute_returns(self, rewards):
        # Generate time steps and calculate discount factors
        t_steps = torch.arange(len(rewards))
        discount_factors = torch.pow(self.gamma, t_steps).to(device)
    
        rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    
        # Calculate returns using discounted sum
        returns = rewards * discount_factors
        returns = returns.flip(dims=(0,)).cumsum(dim=0).flip(dims=(0,)) / discount_factors
    
        # Baseline subtraction to reduce variance
        if self.baseline:
            mean_reward = torch.mean(rewards)
            returns -= mean_reward
        
        return returns
```

### `compute_loss`
Calculates the policy gradient loss: $\mathcal{L}(\theta) = -\sum \log\pi_\theta(a_t \mid s_t) \cdot G_t$

```python
    def compute_loss(self, log_probs, returns):
        # Calculate loss for each time step
        loss = []
        for log_prob, G in zip(log_probs, returns):
            loss.append(-log_prob * G)
            
        # Sum the individual losses to get the total loss
        return torch.stack(loss).sum()
```

---

## 2. Deep Q-Network (Standard DQN & Double DQN)

### `train_step`
Samples from the replay buffer, computes the Bellman target (showing both Standard and Double DQN), and updates the Q-network.

```python
    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        
        self.q_network.train()
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(next_states).to(device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)
        
        # Compute current Q values
        current_q_values = self.q_network(states).gather(1, actions)
        
        # Compute target Q values
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: Use Main Q-network to select action, Target-network to evaluate it
                next_actions = self.q_network(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN: Target-network does both selection and evaluation
                next_q_values = self.target_network(next_states).max(1, keepdim=True)[0]
                
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
            
        # Compute Loss and optimize
        loss = self.criterion(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=5.0)
        self.optimizer.step()
        
        # Polyak Averaging target network
        self.update_target_network()
```

---

## 3. Proximal Policy Optimization (PPO)

### `compute_gae`
Computes the Generalized Advantage Estimation (GAE) to balance variance and bias.

```python
    def compute_gae(self, next_value, next_done):
        rewards = self.buffer.rewards
        values = self.buffer.values + [next_value]
        dones = self.buffer.dones + [next_done]
        
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
            
        returns = [adv + val for adv, val in zip(advantages, self.buffer.values)]
        
        return torch.tensor(advantages, dtype=torch.float32).to(device), torch.tensor(returns, dtype=torch.float32).to(device)
```

### `ppo_update`
Calculates the clipped surrogate objective function and optimizes the Actor-Critic network.

```python
    def ppo_update(self, advantages, returns):
        old_states = torch.tensor(np.array(self.buffer.states), dtype=torch.float32).to(device)
        old_actions = torch.tensor(self.buffer.actions, dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(self.buffer.logprobs, dtype=torch.float32).to(device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        dataset = TensorDataset(old_states, old_actions, old_logprobs, advantages, returns)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        for _ in range(self.epochs):
            for batch_states, batch_actions, batch_logprobs, batch_advantages, batch_returns in dataloader:
                
                # Evaluate new actions
                action_probs, state_values = self.network(batch_states)
                dist = Categorical(action_probs)
                
                new_logprobs = dist.log_prob(batch_actions)
                entropy = dist.entropy()
                
                # Ratio
                ratios = torch.exp(new_logprobs - batch_logprobs)
                
                # Surrogate loss
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # Critic loss
                critic_loss = nn.MSELoss()(state_values.squeeze(), batch_returns)
                
                # Total loss
                loss = actor_loss + self.c1 * critic_loss - self.c2 * entropy.mean()
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=5.0)
                self.optimizer.step()
```

---

## 4. Dyna-Q / Dyna-Q+

### Tabular Q-Learning Update
Standard Temporal Difference update rule for the discrete state-action table.

```python
    def q_learning_update(self, state, action, reward, next_state):
        best_next_q = np.max(self.Q_table[next_state])
        td_target = reward + self.gamma * best_next_q
        self.Q_table[state, action] += self.alpha * (td_target - self.Q_table[state, action])
```

### Planning Loop (Inside `train` loop)
Samples from the learned deterministic model and applies the Dyna-Q+ exploration bonus based on time since last visited ($\tau$).

```python
        # Update Transition Model (happens after real experience)
        if state not in self.model:
            self.model[state] = {}
        self.model[state][action] = (reward, next_state)
        
        # Track visits for Dyna-Q+
        self.last_visited[state, action] = self.time_step
        
        # Planning step
        for _ in range(self.planning_steps):
            s = random.choice(list(self.model.keys()))
            a = random.choice(list(self.model[s].keys()))
            r, s_prime = self.model[s][a]
            
            # Dyna-Q+ Bonus
            if self.dyna_q_plus:
                tau = self.time_step - self.last_visited[s, a]
                r += self.kappa * np.sqrt(tau)
                
            self.q_learning_update(s, a, r, s_prime)
```

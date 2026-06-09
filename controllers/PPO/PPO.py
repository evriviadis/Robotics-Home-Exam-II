# Add the controller Webots Python library path
import sys
webots_path = r'C:\Program Files\Webots\lib\controller\python'
sys.path.append(webots_path)

# Add Webots controlling libraries
from controller import Robot
from controller import Supervisor

# Some general libraries
import os
import time
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# Create an instance of robot
robot = Robot()

# Seed Everything
seed = 42
np.random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Environment(Supervisor):
    """The robot's environment in Webots."""
    
    def __init__(self):
        super().__init__()
                
        # General environment parameters
        self.max_speed = 1.5 # Maximum Angular speed in rad/s
        self.destination_coordinate = np.array([2.45, 0]) # Target (Goal) position
        self.reach_threshold = 0.06 # Distance threshold for considering the destination reached.
        obstacle_threshold = 0.1 # Threshold for considering proximity to obstacles.
        self.obstacle_threshold = 1 - obstacle_threshold
        self.floor_size = np.linalg.norm([8, 8])
        
        # Activate Devices
        #~~ 1) Wheel Sensors
        self.left_motor = robot.getDevice('left wheel')
        self.right_motor = robot.getDevice('right wheel')

        # Set the motors to rotate for ever
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        
        # Zero out starting velocity
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)
        
        #~~ 2) GPS Sensor
        sampling_period = 1 # in ms
        self.gps = robot.getDevice("gps")
        self.gps.enable(sampling_period)
        
        #~~ 3) Enable Touch Sensor
        self.touch = robot.getDevice("touch sensor")
        self.touch.enable(sampling_period)
              
        # List of all available sensors
        available_devices = list(robot.devices.keys())
        # Filter sensors name that contain 'so'
        filtered_list = [item for item in available_devices if 'so' in item and any(char.isdigit() for char in item)]
        filtered_list = sorted(filtered_list, key=lambda x: int(''.join(filter(str.isdigit, x))))

        # Reset
        self.simulationReset()
        self.simulationResetPhysics()
        super(Supervisor, self).step(int(self.getBasicTimeStep()))
        robot.step(200) # take some dummy steps in environment for initialization
        
        # Create dictionary from all available distance sensors and keep min and max of from total values
        self.max_sensor = 0
        self.min_sensor = 0
        self.dist_sensors = {}
        for i in filtered_list:    
            self.dist_sensors[i] = robot.getDevice(i)
            self.dist_sensors[i].enable(sampling_period)
            self.max_sensor = max(self.dist_sensors[i].max_value, self.max_sensor)    
            self.min_sensor = min(self.dist_sensors[i].min_value, self.min_sensor)
           
            
    def normalizer(self, value, min_value, max_value):
        """Performs min-max normalization on the given value."""
        normalized_value = (value - min_value) / (max_value - min_value)        
        return normalized_value
        

    def get_distance_to_goal(self):
        """Calculates and returns the normalized distance from the robot's current position to the goal."""
        gps_value = self.gps.getValues()[0:2]
        current_coordinate = np.array(gps_value)
        distance_to_goal = np.linalg.norm(self.destination_coordinate - current_coordinate)
        normalizied_coordinate_vector = self.normalizer(distance_to_goal, min_value=0, max_value=self.floor_size)
        return normalizied_coordinate_vector
        
    
    def get_sensor_data(self):
        """Retrieves and normalizes data from distance sensors."""
        sensor_data = []
        for z in self.dist_sensors:
            sensor_data.append(self.dist_sensors[z].value)  
            
        sensor_data = np.array(sensor_data)
        normalized_sensor_data = self.normalizer(sensor_data, self.min_sensor, self.max_sensor)
        return normalized_sensor_data
        
    
    def get_observations(self):
        """Obtains and returns the normalized sensor data and current distance to the goal."""
        normalized_sensor_data = np.array(self.get_sensor_data(), dtype=np.float32)
        normalizied_current_coordinate = np.array([self.get_distance_to_goal()], dtype=np.float32)
        state_vector = np.concatenate([normalizied_current_coordinate, normalized_sensor_data], dtype=np.float32)
        return state_vector
    
    
    def reset(self):
        """Resets the environment to its initial state and returns the initial observations."""
        self.simulationReset()
        self.simulationResetPhysics()
        super(Supervisor, self).step(int(self.getBasicTimeStep()))
        return self.get_observations()


    def step(self, action, max_steps):    
        """Takes a step in the environment based on the given action."""
        self.apply_action(action)
        step_reward, done = self.get_reward()
        state = self.get_observations() # New state
        
        # Time-based termination condition
        if (int(self.getTime()) + 1) % max_steps == 0:
            done = True
                
        return state, step_reward, done
        

    def get_reward(self):
        """Calculates and returns the reward based on the current state."""
        done = False
        reward = 0
        
        normalized_sensor_data = self.get_sensor_data()
        normalized_current_distance = self.get_distance_to_goal()
        
        normalized_current_distance *= 100 
        reach_threshold = self.reach_threshold * 100
        
        # (1) Reward according to distance 
        if normalized_current_distance < 42:
            if normalized_current_distance < 10:
                growth_factor = 5
                A = 2.5
            elif normalized_current_distance < 25:
                growth_factor = 4
                A = 1.5
            elif normalized_current_distance < 37:
                growth_factor = 2.5
                A = 1.2
            else:
                growth_factor = 1.2
                A = 0.9
            reward += A * (1 - np.exp(-growth_factor * (1 / normalized_current_distance)))
        else: 
            reward += -normalized_current_distance / 100

        # (2) Reward or punishment based on failure or completion of task
        check_collision = self.touch.value
        if normalized_current_distance < reach_threshold:
            done = True
            reward += 25
            print('+++ SOLVED +++')
        elif check_collision:
            done = True
            reward -= 5
            
        # (3) Punish if close to obstacles
        elif np.any(normalized_sensor_data[normalized_sensor_data > self.obstacle_threshold]):
            reward -= 0.001

        return reward, done


    def apply_action(self, action):
        """Applies the specified action to the robot's motors."""
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        
        if action == 0: # move forward
            self.left_motor.setVelocity(self.max_speed)
            self.right_motor.setVelocity(self.max_speed)
        elif action == 1: # turn right
            self.left_motor.setVelocity(self.max_speed)
            self.right_motor.setVelocity(-self.max_speed)
        elif action == 2: # turn left
            self.left_motor.setVelocity(-self.max_speed)
            self.right_motor.setVelocity(self.max_speed)
        
        robot.step(500)
        
        self.left_motor.setPosition(0)
        self.right_motor.setPosition(0)
        self.left_motor.setVelocity(0)
        self.right_motor.setVelocity(0)           


class ActorCriticNetwork(nn.Module):
    """PPO Actor-Critic Network."""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(ActorCriticNetwork, self).__init__()
        
        # Shared Backbone: 3 -> 64 -> 128
        self.shared_fc1 = nn.Linear(input_size, hidden_size) 
        self.shared_fc2 = nn.Linear(hidden_size, hidden_size*2) 
        
        # Actor Head -> 3 actions
        self.actor_head = nn.Linear(hidden_size*2, output_size)
        
        # Critic Head -> 1 value
        self.critic_head = nn.Linear(hidden_size*2, 1)
    
    def forward(self, x):
        """Forward pass returns action distribution and state value."""
        x = torch.relu(self.shared_fc1(x))
        x = torch.relu(self.shared_fc2(x))
        
        action_logits = self.actor_head(x)
        action_probs = torch.softmax(action_logits, dim=-1)
        state_value = self.critic_head(x)
        
        return action_probs, state_value


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.values = []
        self.dones = []
        
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()


class Agent_PPO():
    """Agent implementing Proximal Policy Optimization (PPO)."""

    def __init__(self, save_path, load_path, num_episodes, max_steps, 
                  learning_rate, gamma, hidden_size, gae_lambda, 
                  clip_epsilon, c1, c2, rollout_steps, epochs, batch_size):
                
        self.save_path = save_path
        self.load_path = load_path
        os.makedirs(self.save_path, exist_ok=True)
        
        # Hyper-parameters
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.c1 = c1 # Critic loss coefficient
        self.c2 = c2 # Entropy bonus coefficient
        self.rollout_steps = rollout_steps
        self.epochs = epochs
        self.batch_size = batch_size
        
        # Initialize Network
        self.network = ActorCriticNetwork(input_size=3, hidden_size=hidden_size, output_size=3).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate)
        
        self.buffer = RolloutBuffer()
        
        # Instance of environment
        self.env = Environment()
               
        
    def save(self, path):
        """Save the trained model parameters."""
        torch.save(self.network.state_dict(), self.save_path + path)
    
    def load(self):
        """Load pre-trained model parameters."""
        self.network.load_state_dict(torch.load(self.load_path, map_location=device))

    def compute_gae(self, next_value, next_done):
        """Compute Generalized Advantage Estimation (GAE)."""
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

    def ppo_update(self, advantages, returns):
        """Perform PPO mini-batch updates."""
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

    def train(self):
        """Train the agent using PPO."""
        start_time = time.time()
        reward_history = []
        best_score = -np.inf
        
        print("Starting PPO Training")
        
        episode = 0
        state = self.env.reset()
        ep_reward = 0
        
        while episode < self.num_episodes:
            
            # Data Collection Rollout
            for step in range(self.rollout_steps):
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    action_probs, state_value = self.network(state_tensor)
                    
                dist = Categorical(action_probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                
                next_state, reward, done = self.env.step(action.item(), self.max_steps)
                
                self.buffer.states.append(state)
                self.buffer.actions.append(action.item())
                self.buffer.logprobs.append(log_prob.item())
                self.buffer.rewards.append(reward)
                self.buffer.values.append(state_value.item())
                self.buffer.dones.append(done)
                
                state = next_state
                ep_reward += reward
                
                if done:
                    episode += 1
                    reward_history.append(ep_reward)
                    if ep_reward > best_score:
                        self.save(path='/best_weights.pt')
                        best_score = ep_reward
                    print(f"Episode {episode}: Score = {ep_reward:.3f}")
                    ep_reward = 0
                    state = self.env.reset()
                    if episode >= self.num_episodes:
                        break
            
            # Perform PPO update
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                _, next_value = self.network(state_tensor)
                next_value = next_value.item()
            
            advantages, returns = self.compute_gae(next_value, done)
            self.ppo_update(advantages, returns)
            self.buffer.clear()
            
         
        # Save final weights and plot reward history
        self.save(path='/final_weights.pt')
        self.plot_rewards(reward_history)        
                
        # Print total training time
        elapsed_time = time.time() - start_time
        elapsed_timedelta = timedelta(seconds=elapsed_time)
        formatted_time = str(elapsed_timedelta).split('.')[0]
        print(f'Total Spent Time: {formatted_time}')
        
              
    def test(self):
        """Evaluate the performance of the trained agent greedily."""
        start_time = time.time()
        rewards = []
        self.load()
        self.network.eval()
        
        for episode in range(1, self.num_episodes+1):
            state = self.env.reset()
            done = False
            ep_reward = 0
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                with torch.no_grad():
                    action_probs, _ = self.network(state_tensor)
                action = action_probs.argmax(dim=-1).item() # Greedy
                state, reward, done = self.env.step(action, self.max_steps)
                ep_reward += reward
            rewards.append(ep_reward)
            print(f"Test Episode {episode}: Score = {ep_reward:.3f}")
        print(f"Mean Score = {np.mean(rewards):.3f}")
        
        elapsed_time = time.time() - start_time
        elapsed_timedelta = timedelta(seconds=elapsed_time)
        formatted_time = str(elapsed_timedelta).split('.')[0]
        print(f'Total Spent Time: {formatted_time}')
    
    
    def plot_rewards(self, rewards):
        """Calculate and plot Simple Moving Average (SMA) of rewards."""
        sma = np.convolve(rewards, np.ones(25)/25, mode='valid')
        
        plt.figure()
        plt.title("Episode Rewards - PPO")
        plt.plot(rewards, label='Raw Reward', color='#142475', alpha=0.45)
        plt.plot(sma, label='SMA 25', color='#f0c52b')
        plt.xlabel("Episode")
        plt.ylabel("Rewards")
        plt.legend()
        
        plt.savefig(self.save_path + '/reward_plot.png', format='png', dpi=1000, bbox_inches='tight')
        plt.tight_layout()
        plt.grid(True)
        # plt.show()
        plt.clf()
        plt.close()
            

if __name__ == '__main__':
    # Parameters
    save_path = './results'   
    load_path = './results/final_weights.pt'
    train_mode = False # Set to False to load weights and test
    
    num_episodes = 2000 if train_mode else 10
    max_steps = 100 if train_mode else 500
    learning_rate = 3e-4
    gamma = 0.99
    hidden_size = 64
    gae_lambda = 0.95
    clip_epsilon = 0.2
    c1 = 0.5
    c2 = 0.01
    rollout_steps = 2048
    epochs = 4
    batch_size = 64

    # Agent Instance
    agent = Agent_PPO(save_path, load_path, num_episodes, max_steps, 
                      learning_rate, gamma, hidden_size, gae_lambda,
                      clip_epsilon, c1, c2, rollout_steps, epochs, batch_size)
    
    if train_mode:
        agent.train()
    else:
        agent.test()

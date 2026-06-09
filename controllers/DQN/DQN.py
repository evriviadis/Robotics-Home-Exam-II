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
import random
from collections import deque
from datetime import timedelta
import matplotlib.pyplot as plt

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim

# Create an instance of robot
robot = Robot()

# Seed Everything
seed = 42
np.random.seed(seed)
random.seed(seed)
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
        
        normalized_current_distance *= 100 # The value is between 0 and 1. Multiply by 100 will make the function work better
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


class QNetwork(nn.Module):
    """Neural network mapping state to Q-values."""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(QNetwork, self).__init__()
        # Architecture: 3 -> 64 -> 128 -> 3
        self.fc1 = nn.Linear(input_size, hidden_size) 
        self.fc2 = nn.Linear(hidden_size, hidden_size*2) 
        self.fc3 = nn.Linear(hidden_size*2, output_size)
    
    def forward(self, x):
        """Performs the forward pass to predict Q-values."""
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)  # Raw regression target, NO softmax
        return x


class ReplayBuffer:
    """Experience Replay Buffer for DQN."""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return (np.array(states), np.array(actions), np.array(rewards, dtype=np.float32), 
                np.array(next_states), np.array(dones, dtype=np.float32))
    
    def __len__(self):
        return len(self.buffer)


class Agent_DQN():
    """Agent implementing the Deep Q-Network (DQN) with Double DQN extension."""

    def __init__(self, save_path, load_path, num_episodes, max_steps, 
                  learning_rate, gamma, hidden_size, batch_size, 
                  buffer_capacity, tau, double_dqn=True):
                
        self.save_path = save_path
        self.load_path = load_path
        os.makedirs(self.save_path, exist_ok=True)
        
        # Hyper-parameters
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.double_dqn = double_dqn
        
        # Exploration variables
        self.epsilon_start = 1.0
        self.epsilon_end = 0.05
        # Decay epsilon so it reaches 0.05 around 80% of training
        self.epsilon_decay = np.exp(np.log(self.epsilon_end / self.epsilon_start) / (0.8 * self.num_episodes))
        
        # Initialize Networks
        self.q_network = QNetwork(input_size=3, hidden_size=hidden_size, output_size=3).to(device)
        self.target_network = QNetwork(input_size=3, hidden_size=hidden_size, output_size=3).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer & Replay Buffer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        self.memory = ReplayBuffer(buffer_capacity)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Instance of environment
        self.env = Environment()
               
        
    def save(self, path):
        """Save the trained model parameters."""
        torch.save(self.q_network.state_dict(), self.save_path + path)
    
    def load(self):
        """Load pre-trained model parameters."""
        self.q_network.load_state_dict(torch.load(self.load_path, map_location=device))
        self.target_network.load_state_dict(self.q_network.state_dict())

    def update_target_network(self):
        """Soft update of target network using Polyak averaging."""
        for target_param, q_param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * q_param.data + (1.0 - self.tau) * target_param.data)
            
    def select_action(self, state, epsilon):
        """Select action using epsilon-greedy policy."""
        if random.random() < epsilon:
            return random.randint(0, 2)
        
        self.q_network.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()

    def train_step(self):
        """Perform a single optimization step by sampling from replay buffer."""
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
                # Double DQN: Use Q-network to select action, Target-network to evaluate it
                next_actions = self.q_network(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN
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

    def train(self):
        """Train the agent using the DQN algorithm."""
        start_time = time.time()
        reward_history = []
        best_score = -np.inf
        epsilon = self.epsilon_start
        
        print("Starting DQN Training (Double DQN: {})".format(self.double_dqn))
        
        for episode in range(1, self.num_episodes+1):
            state = self.env.reset()
            ep_reward = 0
            
            while True:
                action = self.select_action(state, epsilon)
                next_state, reward, done = self.env.step(action, self.max_steps)
                
                # Store experience in replay buffer
                self.memory.push(state, action, reward, next_state, done)
                
                state = next_state
                ep_reward += reward
                
                # Perform an optimization step
                self.train_step()

                if done:
                    reward_history.append(ep_reward)
                    if ep_reward > best_score:
                        self.save(path='/best_weights.pt')
                        best_score = ep_reward
                    
                    print(f"Episode {episode}: Score = {ep_reward:.3f}, Epsilon = {epsilon:.3f}")
                    break
            
            # Decay Epsilon
            epsilon = max(self.epsilon_end, epsilon * self.epsilon_decay)
         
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
        self.q_network.eval()
        
        for episode in range(1, self.num_episodes+1):
            state = self.env.reset()
            done = False
            ep_reward = 0
            while not done:
                action = self.select_action(state, epsilon=0.0) # Greedy action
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
        plt.title("Episode Rewards - DQN")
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
    learning_rate = 1e-3
    gamma = 0.99
    hidden_size = 64
    batch_size = 64
    buffer_capacity = 50000
    tau = 0.005

    # Agent Instance
    agent = Agent_DQN(save_path, load_path, num_episodes, max_steps, 
                      learning_rate, gamma, hidden_size, batch_size,
                      buffer_capacity, tau, double_dqn=True)
    
    if train_mode:
        agent.train()
    else:
        agent.test()

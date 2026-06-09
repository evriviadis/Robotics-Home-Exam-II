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
from datetime import timedelta
import matplotlib.pyplot as plt

# Create an instance of robot
robot = Robot()

# Seed Everything
seed = 42
np.random.seed(seed)
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)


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


class Agent_Dyna_Q():
    """Agent implementing Dyna-Q and Dyna-Q+ algorithms."""

    def __init__(self, save_path, load_path, num_episodes, max_steps, 
                  learning_rate, gamma, planning_steps, num_bins, 
                  dyna_q_plus=True, kappa=1e-4):
                
        self.save_path = save_path
        self.load_path = load_path
        os.makedirs(self.save_path, exist_ok=True)
        
        # Hyper-parameters
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.alpha = learning_rate
        self.gamma = gamma
        self.planning_steps = planning_steps
        self.num_bins = num_bins
        self.total_states = num_bins ** 3
        self.num_actions = 3
        
        # Dyna-Q+ Parameters
        self.dyna_q_plus = dyna_q_plus
        self.kappa = kappa
        self.time_step = 0
        
        # Exploration variables
        self.epsilon_start = 1.0
        self.epsilon_end = 0.05
        self.epsilon_decay = np.exp(np.log(self.epsilon_end / self.epsilon_start) / (0.8 * self.num_episodes))
        
        # Initialize Q-table, Model, and Visit Tracker
        self.Q_table = np.zeros((self.total_states, self.num_actions))
        self.model = {}
        self.last_visited = np.zeros((self.total_states, self.num_actions))
        
        # Instance of environment
        self.env = Environment()
               
    def discretize_state(self, state):
        """Map the 3 continuous values [0, 1] to integer bins [0, num_bins-1]."""
        bins = np.clip(np.floor(state * self.num_bins), 0, self.num_bins - 1).astype(int)
        discrete_state = bins[0] * (self.num_bins ** 2) + bins[1] * self.num_bins + bins[2]
        return discrete_state
        
    def save(self, path):
        """Save the trained Q-table."""
        np.save(self.save_path + path, self.Q_table)
    
    def load(self):
        """Load pre-trained Q-table."""
        self.Q_table = np.load(self.load_path)

    def select_action(self, state, epsilon):
        """Select action using epsilon-greedy policy."""
        if random.random() < epsilon:
            return random.randint(0, self.num_actions - 1)
        return np.argmax(self.Q_table[state])

    def q_learning_update(self, state, action, reward, next_state):
        """Perform a single tabular Q-learning update."""
        best_next_q = np.max(self.Q_table[next_state])
        td_target = reward + self.gamma * best_next_q
        self.Q_table[state, action] += self.alpha * (td_target - self.Q_table[state, action])

    def train(self):
        """Train the agent using the Dyna-Q algorithm."""
        start_time = time.time()
        reward_history = []
        best_score = -np.inf
        epsilon = self.epsilon_start
        
        print(f"Starting Dyna-Q Training (Dyna-Q+: {self.dyna_q_plus})")
        
        for episode in range(1, self.num_episodes+1):
            continuous_state = self.env.reset()
            state = self.discretize_state(continuous_state)
            ep_reward = 0
            
            while True:
                self.time_step += 1
                
                action = self.select_action(state, epsilon)
                continuous_next_state, reward, done = self.env.step(action, self.max_steps)
                next_state = self.discretize_state(continuous_next_state)
                
                # Real experience Q-update
                self.q_learning_update(state, action, reward, next_state)
                
                # Update Transition Model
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
                    
                    if self.dyna_q_plus:
                        tau = self.time_step - self.last_visited[s, a]
                        r += self.kappa * np.sqrt(tau)
                        
                    self.q_learning_update(s, a, r, s_prime)
                
                state = next_state
                ep_reward += reward
                
                if done:
                    reward_history.append(ep_reward)
                    if ep_reward > best_score:
                        self.save(path='/best_Q_table.npy')
                        best_score = ep_reward
                    
                    print(f"Episode {episode}: Score = {ep_reward:.3f}, Epsilon = {epsilon:.3f}")
                    break
            
            # Decay Epsilon
            epsilon = max(self.epsilon_end, epsilon * self.epsilon_decay)
         
        # Save final weights and plot reward history
        self.save(path='/final_Q_table.npy')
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
        
        for episode in range(1, self.num_episodes+1):
            continuous_state = self.env.reset()
            state = self.discretize_state(continuous_state)
            done = False
            ep_reward = 0
            while not done:
                action = self.select_action(state, epsilon=0.0) # Greedy
                continuous_state, reward, done = self.env.step(action, self.max_steps)
                state = self.discretize_state(continuous_state)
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
        plt.title("Episode Rewards - Dyna-Q")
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
    load_path = './results/final_Q_table.npy'
    train_mode = False # Set to False to load Q_table and test
    
    num_episodes = 2000 if train_mode else 10
    max_steps = 100 if train_mode else 500
    learning_rate = 0.1
    gamma = 0.99
    planning_steps = 20
    num_bins = 20
    
    # Bonus Feature
    dyna_q_plus = True
    kappa = 1e-4

    # Agent Instance
    agent = Agent_Dyna_Q(save_path, load_path, num_episodes, max_steps, 
                         learning_rate, gamma, planning_steps, num_bins,
                         dyna_q_plus, kappa)
    
    if train_mode:
        agent.train()
    else:
        agent.test()

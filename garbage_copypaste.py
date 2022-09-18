import gym
import math
import random
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
# import torchvision.transforms as T
from tqdm import tqdm

from pettingzoo.classic import chess_v5


env = chess_v5.env()

# set up matplotlib
is_ipython = 'inline' in matplotlib.get_backend()
if is_ipython:
    from IPython import display

plt.ion()

# if gpu is to be used
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))


class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([],maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQN(nn.Module):

    def __init__(self, inputs, outputs):
        super(DQN, self).__init__()
        
        self.linear_1 = nn.Linear(inputs, 128)
        self.linear_2 = nn.Linear(128, 128)
        self.linear_3 = nn.Linear(128, outputs)

    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
        x = x.to(device)
        x = F.relu(self.linear_1(x))
        x = F.relu(self.linear_2(x))
        x = F.relu(self.linear_3(x))
        return x

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # Compute a mask of non-final states and concatenate the batch elements
    # (a final state would've been the one after which simulation ended)
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                        batch.next_state)), device=device, dtype=torch.bool)

    non_final_next_states = torch.stack([s for s in batch.next_state if s is not None], dim=1).T
    state_batch = torch.stack(batch.state, dim=1).T
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # columns of actions taken. These are the actions which would've been taken
    # for each batch state according to policy_net
    state_action_values = policy_net(state_batch).gather(1, action_batch.reshape(-1, 1))

    # Compute V(s_{t+1}) for all next states.
    # Expected values of actions for non_final_next_states are computed based
    # on the "older" target_net; selecting their best reward with max(1)[0].
    # This is merged based on the mask, such that we'll have either the expected
    # state value or 0 in case the state was final.
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    next_state_values[non_final_mask] = target_net(non_final_next_states).max(1)[0].detach()
    # Compute the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Compute Huber loss
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    for param in policy_net.parameters():
        param.grad.data.clamp_(-1, 1)
    optimizer.step()

def sample_valid_random_action(observation:np.array, done:bool) -> int:
    """Method to sample a random valid action for a given observation

    Args:
        observation (np.array): The observation
        done (bool): If the agent is done or not
    Returns:
        int or None: The action or None if the agent is done (as required by pettingyzoo)
    """
    if done:
        return None
    else:
        return random.choice(np.nonzero(observation["action_mask"])[0])


def select_action(state, done):
    if done:
        return None
    
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            valid_mask = state["action_mask"]
            obs = torch.from_numpy(state["observation"]).float()
            obs = obs.flatten()
            policy_output = policy_net(obs)
            policy_output_valid = policy_output * valid_mask

            if sum(policy_output_valid) == 0:
                print("Warning, agent is clueless, taking random action")
                action = sample_valid_random_action(state, done)
            else:
                action = policy_output_valid.argmax().item()


            # print("Action agent", action)
            return action
    else:
        action = sample_valid_random_action(state, done)
        # print("random action:", action)
        return action

if __name__ == "__main__":
    BATCH_SIZE = 128
    GAMMA = 0.999
    EPS_START = 0.9
    EPS_END = 0.05
    EPS_DECAY = 200
    TARGET_UPDATE = 10

    # Get screen size so that we can initialize layers correctly based on shape
    # returned from AI gym. Typical dimensions at this point are close to 3x40x90
    # which is the result of a clamped and down-scaled render buffer in get_screen()

    # Get number of actions from gym action space
    n_actions = 4672
    n_observation = 7104

    policy_net = DQN(n_observation, n_actions).to(device)
    target_net = DQN(n_observation, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.RMSprop(policy_net.parameters())
    memory = ReplayMemory(10000)


    steps_done = 0


    episode_durations = []


    def plot_durations():
        plt.figure(2)
        plt.clf()
        durations_t = torch.tensor(episode_durations, dtype=torch.float)
        plt.title('Training...')
        plt.xlabel('Episode')
        plt.ylabel('Duration')
        plt.plot(durations_t.numpy())
        # Take 100 episode averages and plot them too
        if len(durations_t) >= 100:
            means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
            means = torch.cat((torch.zeros(99), means))
            plt.plot(means.numpy())

        plt.pause(0.001)  # pause a bit so that plots are updated
        if is_ipython:
            display.clear_output(wait=True)
            display.display(plt.gcf())



    counter = 0
    num_episodes = 50
    for i_episode in tqdm(range(num_episodes)):
        # Initialize the environment and state
        env.reset()


        for agent in env.agent_iter():

            state, reward, done, info = env.last()
            # Select and perform an action
            action = select_action(state, done)

            env.step(action)

            reward = torch.tensor([reward], device=device)

            if not done:
                next_state = env.last()[0]
            else:
                next_state = None

            if next_state:
                next_state_obs = torch.from_numpy(next_state["observation"]).float().flatten()
            else:
                next_state_obs = None

            optimize_model()
            if done:
                break

            # Note: Order is important, have to break if done, before we push None-action to memory
            # Store the transition in memory
            state_flattened = torch.from_numpy(state["observation"]).float().flatten()
            action_torch = torch.from_numpy(np.array([action], np.int64))
            memory.push(state_flattened, action_torch, next_state_obs, reward)

            # Move to the next state
            state = next_state

            # Perform one step of the optimization (on the policy network)


            counter += 1

        # Update the target network, copying all weights and biases in DQN
        if i_episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

    torch.save(policy_net.state_dict(), "policy.pth")

    print('Complete')
    env.render()
    env.close()
    plt.ioff()
    plt.show()
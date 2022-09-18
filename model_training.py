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

from model import DQN, select_action
from replaymemory import ReplayMemory, Transition



# if gpu is to be used
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

optimize_steps = 0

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

    global optimize_steps
    optimize_steps += 1

    if optimize_steps % 1000 == 0:
        print("Loss:", loss.item())


if __name__ == "__main__":

    MODEL_PATH = r"policy.pth"

    BATCH_SIZE = 128
    GAMMA = 0.999
    TARGET_UPDATE = 10
    
    env = chess_v5.env()

    N_ACTIONS = 4672
    N_OBSERVATIONS = 7104

    policy_net = DQN(N_OBSERVATIONS, N_ACTIONS, device).to(device)
    target_net = DQN(N_OBSERVATIONS, N_ACTIONS, device).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters())
    memory = ReplayMemory(10000)

    steps_done = 0

    episode_durations = []

    num_episodes = 1000
    for i_episode in tqdm(range(num_episodes)):
        # Initialize the environment and state
        env.reset()

        for agent in env.agent_iter():

            state, reward, done, info = env.last()
            # Select and perform an action
            action = select_action(policy_net, state, done)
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

        # Update the target network, copying all weights and biases in DQN
        if i_episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

    torch.save(policy_net.state_dict(), MODEL_PATH)

    print("Finished training")

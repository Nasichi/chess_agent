import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math
import numpy as np


steps_done = 0

EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 200

class DQN(nn.Module):

    def __init__(self, inputs, outputs, device):
        super(DQN, self).__init__()
        
        self.linear_1 = nn.Linear(inputs, 128)
        self.linear_2 = nn.Linear(128, 128)
        self.linear_3 = nn.Linear(128, outputs)

        self.device = device

    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
        x = x.to(self.device)
        x = F.relu(self.linear_1(x))
        x = F.relu(self.linear_2(x))
        x = F.relu(self.linear_3(x))
        return x

def call_policy(policy:nn.Module, state:dict, done:bool, verbosity:bool=0) -> int:
    """_summary_

    Args:
        policy (nn.Module): _description_
        state (dict): _description_
        done (bool): _description_
        verbosity (bool, optional): _description_. Defaults to 0.

    Returns:
        int: _description_
    """

    if done:
        return None

    valid_mask = state["action_mask"]
    obs = torch.from_numpy(state["observation"]).float()
    obs = obs.flatten()
    policy_output = policy(obs)
    # TODO what does .detach() do?
    policy_output_valid = policy_output.detach().numpy() * valid_mask

    if sum(policy_output_valid) == 0:
        print("Warning, agent is clueless, taking random action")
        action = sample_valid_random_action(state, done)
    else:
        action = policy_output_valid.argmax().item()

    return action


def select_action(policy:nn.Module, state:dict, done:bool, verbosity=1) -> int:
    """Method to select an action, either by the policy or random. 

    If done is true returns None, according to pettingzoo classic requirement

    Args:
        policy (nn.Module): The network
        state (dict): The state dictionary with valid action mask and the observation as defined by pettingzoo
        done (bool): True if the env is done
        verbosity(int, optional): 0 for no prints, 1 for warnings, 2 for all prints

    Returns:
        int: The action (integer between 0 and 4672)
    """
    if done:
        return None
    
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            action = call_policy(policy, state, done, verbosity)
            return action
    else:
        action = sample_valid_random_action(state, done)
        # print("random action:", action)
        return action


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
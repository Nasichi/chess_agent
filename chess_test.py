# %%
from pettingzoo.classic import chess_v5
from pettingzoo.utils.conversions import aec_to_parallel
import torch
import numpy as np
import random
import time
import supersuit as ss
from stable_baselines3 import A2C
from stable_baselines3.common.env_checker import check_env
import tkinter

from Chessboard import Chessboard
from garbage_copypaste import DQN


def call_policy(policy, state, done):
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


# %%
if __name__ == "__main__":
    env = chess_v5.env()
    env.reset()

    # GUI stuff
    root = tkinter.Tk()
    gui = Chessboard(root)
    gui.pack(side="top", fill="both", expand="true", padx=10, pady=10)
    
    n_actions = 4672
    n_observation = 7104
    policy = DQN(n_observation, n_actions)
    policy.load_state_dict(torch.load("policy.pth"))
    policy.eval()

    chessboard_list = [] # List that contains string representations of the chessboard

    board = env.render(mode="ansi")
    chessboard_list.append(board)
    gui.update_pieces(board)
    # check_env(env)
   

    # model = A2C('MlpPolicy', env, verbose=1)
    # model.learn(total_timesteps=10000)

    for agent in env.agent_iter():
        observation, reward, done, info = env.last()
        # action = policy(observation, agent)
        # action = env.action_space(agent).sample()
        # action = sample_valid_random_action(observation=observation, done=done)
        action = call_policy(policy, observation, done)
        env.step(action)
        board = env.render(mode="ansi")
        chessboard_list.append(board)
        gui.update_pieces(board)
        gui.update()
        time.sleep(0.5)

    # root.mainloop()
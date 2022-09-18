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
from model_training import DQN
import model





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
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_actions = 4672
    n_observation = 7104
    policy = DQN(n_observation, n_actions, device)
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
        action = model.call_policy(policy, observation, done)
        env.step(action)
        board = env.render(mode="ansi")
        chessboard_list.append(board)
        gui.update_pieces(board)
        gui.update()
        time.sleep(1)

    print("Done")
    root.mainloop()
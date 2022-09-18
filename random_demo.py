from pettingzoo.utils import random_demo
from pettingzoo.classic import chess_v5

if __name__ == "__main__":
    env = chess_v5.env()
    env.reset()

    random_demo(env, render=True, episodes=1)

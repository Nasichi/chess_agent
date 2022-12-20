# This code was provided by chatGPT (Thanks Mr. ChatGpt)
import gym
import chess
import numpy as np

class ChessEnv(gym.Env):
    def __init__(self):
        self.board = chess.Board()
        self.action_space = chess.STARTING_FEN
        self.observation_space = self._board_to_observation()
    
    def _board_to_observation(self):
        # Convert the chess board to a numerical representation that can be input to the RL model
        board_array = np.array(self.board.board_fen())
        return board_array
    
    # TODO use this idea to start at "easier" custom positionsss
    # def reset(self):
    #     # Set the initial board position using the chess library's Board class
    #     self.board.set_board_fen("k7/8/8/8/8/8/8/K6B w - - 0 1")
    #     self.observation_space = self._board_to_observation()
    #     return self.observation_space


    def reset(self):
        self.board.reset()
        self.observation_space = self._board_to_observation()
        return self.observation_space
    
    def step(self, action):
        self.board.push(chess.Move.from_uci(action))
        reward = self._get_reward()
        done = self.board.is_game_over()
        next_observation = self._board_to_observation()
        return next_observation, reward, done, {}
    
    def _get_reward(self):
        # Define the reward signal based on the outcome of the game
        result = self.board.result()
        if result == "1-0":
            return 1
        elif result == "0-1":
            return -1
        else:
            return 0

    # TODO use this idea to adjust reward based on pieces captured
    # def _get_reward2(self):
    #     # Check if a piece was captured or lost in the current turn
    #     captured_piece = self.board.pop()
    #     lost_piece = self.board.pop(True)
    #     if captured_piece is not None:
    #         # Return a positive reward for capturing a piece
    #         return 1
    #     elif lost_piece is not None:
    #         # Return a negative reward for lossing a piece
    #         return -1
    #     else:
    #         # Return 0 if no pieces were captured or lost in the current turn
    #         return 0



def fen_to_alphazero(fen: str) -> np.ndarray:
    board = chess.Board(fen)

    def map_piece(piece: chess.Piece) -> int:
        if piece is None:
            return 0
        color_offset = 0 if piece.color == chess.WHITE else 6
        piece_type_offset = {
            chess.PAWN: 1,
            chess.KNIGHT: 2,
            chess.BISHOP: 3,
            chess.ROOK: 4,
            chess.QUEEN: 5,
            chess.KING: 6
        }[piece.piece_type]
        return color_offset + piece_type_offset

    def map_square(square: chess.Square) -> int:
        file = square % 8
        rank = square // 8
        return 8 * rank + file

    channels = np.zeros((8, 8, 19), dtype=np.float32)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            channels[map_square(square) // 8, map_square(square) % 8, map_piece(piece)] = 1.0

    # TODO channels here probably wrong, some channels missing
    channels[:, :, 7] = (board.turn * 2) - 1  # side to move (0 for white, 1 for black)
    channels[:, :, 8] = (board.castling_rights & chess.BB_H1) != 0  # white can castle kingside
    channels[:, :, 9] = (board.castling_rights & chess.BB_A1) != 0  # white can castle queenside
    channels[:, :, 10] = (board.castling_rights & chess.BB_H8) != 0  # black can castle kingside
    channels[:, :, 11] = (board.castling_rights & chess.BB_A8) != 0  # black can castle queenside
    if board.ep_square:
        channels[map_square(board.ep_square) // 8, map_square(board.ep_square) % 8, 12] = 1.0
    return channels

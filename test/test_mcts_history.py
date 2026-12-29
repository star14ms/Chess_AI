"""MCTS leaves must be observed with the real game history (AlphaZero input planes).

Node boards are copied without a move stack, so the leaf observation is rebuilt from
the root's history board plus the moves down the tree. It must equal the observation
of the same position reached with the full game stack, repetition planes included.
"""
import os
import sys

import chess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MCTS"))

from chess_gym.chess_custom import LegacyChessBoard  # noqa: E402
from mcts_algorithm import MCTS  # noqa: E402
from mcts_node import MCTSNode  # noqa: E402

H = 8


def _leaf_obs(game_board, path_ucis):
    root = MCTSNode(game_board.copy(stack=False))
    root.history_board = MCTS.make_history_board(game_board, H)
    node = root
    for uci in path_ucis:
        move = chess.Move.from_uci(uci)
        child_board = node.board.copy(stack=False)
        child_board.push(move)
        node = MCTSNode(child_board, parent=node, move_leading_here=move)
    obs = MCTS._observation_with_history(None, node, node.board, H)
    stack_size_after = len(root.history_board.move_stack)
    return obs, stack_size_after, len(MCTS.make_history_board(game_board, H).move_stack)


def _full_obs(game_board, path_ucis):
    board = game_board.copy(stack=True)
    for uci in path_ucis:
        board.push_uci(uci)
    return board.get_board_vector(history_steps=H)


def _play(ucis):
    board = LegacyChessBoard()
    for uci in ucis:
        board.push_uci(uci)
    return board


def test_leaf_matches_full_history():
    game = _play(["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3"])
    path = ["d7d6", "b1d2", "c8g4"]
    leaf, after, before = _leaf_obs(game, path)
    np.testing.assert_array_equal(leaf, _full_obs(game, path))
    assert after == before  # root history board is restored after each leaf


def test_repetitions_beyond_window_are_counted():
    # Knights shuffle back and forth: the position repeats further back than 8 plies.
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 3
    game = _play(["e2e4", "e7e5"] + shuffle)
    path = ["g1f3", "g8f6"]
    leaf, _, _ = _leaf_obs(game, path)
    full = _full_obs(game, path)
    np.testing.assert_array_equal(leaf, full)
    assert full[12].any() and full[13].any()  # current position seen twice or more before


def test_root_without_history_board_falls_back_to_fen_only():
    game = _play(["e2e4", "e7e5"])
    root = MCTSNode(game.copy(stack=False))
    obs = MCTS._observation_with_history(None, root, root.board, H)
    assert obs[14:14 * H].sum() == 0  # no previous frames


def test_env_reset_replays_history_moves():
    from chess_gym.envs.chess_env import ChessEnv

    env = ChessEnv(
        observation_mode="vector", render_mode=None, save_video_folder=None, action_space_size=4672, history_steps=H
    )
    start = chess.STARTING_FEN
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5"]
    obs, _ = env.reset(options={"fen": start, "moves": moves})
    assert len(env.board.move_stack) == len(moves)
    np.testing.assert_array_equal(obs, _play(moves).get_board_vector(history_steps=H))

"""AlphaZero-style input planes and side-to-move relative 4672 action ids (LegacyChessBoard).

Run: PYTHONPATH=. python -m pytest test/test_board_representation.py -q
"""
import os
import random
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_gym.chess_custom import LegacyChessBoard  # noqa: E402

H = 8
STEP = 14
COLOUR = H * STEP  # first constant plane


def random_game(seed: int, plies: int = 60, start_fen: str = chess.STARTING_FEN):
    rng = random.Random(seed)
    board = LegacyChessBoard(start_fen)
    moves = []
    for _ in range(plies):
        legal = list(board.legal_moves)
        if not legal:
            break
        move = rng.choice(legal)
        moves.append(move)
        board.push(move)
    return moves


def mirror(move: chess.Move) -> chess.Move:
    return chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion)


def test_action_ids_round_trip_and_are_unique():
    for seed in range(20):
        board = LegacyChessBoard()
        for move in random_game(seed):
            ids = {}
            for legal in board.legal_moves:
                action_id = board.move_to_action_id(legal)
                assert action_id is not None and 1 <= action_id <= 4672
                assert action_id not in ids, f"duplicate id {action_id}: {legal} vs {ids[action_id]}"
                ids[action_id] = legal
                assert board.action_id_to_move(action_id) == legal
            assert sorted(ids) == board.legal_actions
            board.push(move)


def test_colour_mirrored_games_see_identical_inputs_and_actions():
    """A game and its colour-mirrored twin differ only in the colour (and move-count) plane."""
    for seed in range(10):
        moves = random_game(seed)
        board = LegacyChessBoard()
        twin = LegacyChessBoard(chess.Board().mirror().fen())
        for move in moves:
            a = board.get_board_vector(H)
            b = twin.get_board_vector(H)
            assert np.array_equal(a[:COLOUR], b[:COLOUR])
            # COLOUR + 1 is the fullmove counter: the twin starts with Black, so it ticks a ply later
            assert np.array_equal(a[COLOUR + 2:], b[COLOUR + 2:])
            assert a[COLOUR, 0, 0] == -b[COLOUR, 0, 0]
            assert board.move_to_action_id(move) == twin.move_to_action_id(mirror(move))
            board.push(move)
            twin.push(mirror(move))


def test_side_to_move_sees_own_pieces_at_the_bottom():
    board = LegacyChessBoard()
    own_pawns = board.get_board_vector(H)[0]
    assert own_pawns[1].sum() == 8 and own_pawns[6].sum() == 0
    board.push_san("e4")  # Black to move: Black's pawns are now "own" and at the bottom
    obs = board.get_board_vector(H)
    assert obs[0][1].sum() == 8 and obs[0][6].sum() == 0
    assert obs[6][6].sum() == 7  # White pawns (opponent) seen from Black: e-pawn moved off rank 6
    # previous frame (before e4) is also seen from Black's side with Black as "own"
    assert obs[STEP + 6][6].sum() == 8


def test_missing_history_is_zero():
    board = LegacyChessBoard("8/6k1/1R5p/5p1P/5P1K/6P1/8/r7 b - - 3 58")
    obs = board.get_board_vector(H)
    assert obs[:STEP].sum() > 0
    assert obs[STEP:COLOUR].sum() == 0  # no earlier positions -> zeros, including repetition planes
    board.push_san("Ra2")
    obs = board.get_board_vector(H)
    assert obs[STEP:2 * STEP].sum() > 0 and obs[2 * STEP:COLOUR].sum() == 0


def test_full_history_fills_every_step():
    board = LegacyChessBoard()
    for move in random_game(3, plies=12):
        board.push(move)
    obs = board.get_board_vector(H)
    for step in range(H):
        assert obs[step * STEP:step * STEP + 12].sum() > 0


def test_repetition_planes_count_beyond_the_window():
    board = LegacyChessBoard()
    obs = board.get_board_vector(H)
    assert obs[12].max() == 0 and obs[13].max() == 0
    for san in ["Nf3", "Nf6", "Ng1", "Ng8"]:
        board.push_san(san)
    obs = board.get_board_vector(H)
    assert obs[12].max() == 1 and obs[13].max() == 0  # start position seen once before
    for san in ["Nf3", "Nf6", "Ng1", "Ng8"]:
        board.push_san(san)
    obs = board.get_board_vector(H)
    assert obs[12].max() == 1 and obs[13].max() == 1  # twice before (8 plies back: outside the 8-frame window)
    assert obs[4 * STEP + 12].max() == 1  # step 4 (start position 4 plies ago) seen once before it
    board.push_san("e4")  # irreversible: no repetition for the new position
    assert board.get_board_vector(H)[12].max() == 0


def test_castling_planes_are_relative():
    board = LegacyChessBoard("r3k2r/8/8/8/8/8/8/4K2R w Kkq - 0 1")
    obs = board.get_board_vector(H)
    own_k, own_q, opp_k, opp_q = (obs[COLOUR + 2 + i, 0, 0] for i in range(4))
    assert (own_k, own_q, opp_k, opp_q) == (1, 0, 1, 1)
    board.push_san("Kd1")
    obs = board.get_board_vector(H)
    assert tuple(obs[COLOUR + 2 + i, 0, 0] for i in range(4)) == (1, 1, 0, 0)


def test_promotions_encode_for_both_colours():
    white = LegacyChessBoard("8/P6k/8/8/8/8/7K/8 w - - 0 1")
    black = LegacyChessBoard("8/7k/8/8/8/8/p6K/8 b - - 0 1")
    for promo in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        w = white.move_to_action_id(chess.Move(chess.A7, chess.A8, promo))
        b = black.move_to_action_id(chess.Move(chess.A2, chess.A1, promo))
        assert w == b and white.action_id_to_move(w).promotion == promo

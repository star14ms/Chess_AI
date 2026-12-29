"""Game-end checks must not change the board, and must match python-chess.

BaseChessBoard.pop() used to drop the popped move, so python-chess repetition checks
(`move = self.pop()`) failed and the fallback code replayed moves, corrupting any board
with a move stack (seen as kings vanishing / duplicated after is_game_over()).
"""
import os
import random
import sys

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chess_gym.chess_custom import LegacyChessBoard  # noqa: E402


def test_pop_returns_the_move():
    board = LegacyChessBoard()
    board.push_uci("e2e4")
    assert board.pop() == chess.Move.from_uci("e2e4")


def test_outcome_keeps_board_and_matches_python_chess():
    rng = random.Random(3)
    repetitions = 0
    for _ in range(60):
        ours, ref = LegacyChessBoard(), chess.Board()
        for _ in range(rng.randint(5, 120)):
            moves = list(ref.legal_moves)
            if not moves:
                break
            move = rng.choice(moves)
            if len(ref.move_stack) >= 2 and rng.random() < 0.4:  # shuffle back to force repetitions
                back = ref.move_stack[-2]
                undo = chess.Move(back.to_square, back.from_square)
                move = undo if undo in moves else move
            ours.push(move)
            ref.push(move)
            fen, stack = ours.fen(), len(ours.move_stack)
            got, want = ours.outcome(claim_draw=True), ref.outcome(claim_draw=True)
            assert (ours.fen(), len(ours.move_stack)) == (fen, stack)
            assert (got and got.termination) == (want and want.termination)
            if want:
                repetitions += want.termination == chess.Termination.THREEFOLD_REPETITION
                break
    assert repetitions > 0

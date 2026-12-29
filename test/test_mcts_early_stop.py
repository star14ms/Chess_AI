"""KLD-gain early stop: forced positions stop at min_iterations, the cap is respected, off by default."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "MCTS"))

from chess_gym.chess_custom import LegacyChessBoard  # noqa: E402
from mcts_algorithm import MCTS  # noqa: E402
from mcts_node import MCTSNode  # noqa: E402


class _UniformNet(torch.nn.Module):
    """Uniform policy, value 0: search alone decides."""

    def forward(self, x):
        return torch.zeros(x.shape[0], 4672), torch.zeros(x.shape[0], 1)


def _search(fen, iterations, batch_size, **kwargs):
    board = LegacyChessBoard(fen)
    mcts = MCTS(_UniformNet(), device="cpu", action_space_size=4672, history_steps=8,
                dirichlet_epsilon=0.0, **kwargs)
    root = MCTSNode(board.copy(stack=False))
    root.history_board = MCTS.make_history_board(board, 8)
    mcts.search(root, iterations, batch_size=batch_size)
    return mcts.last_search_iterations


MATE_IN_ONE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"  # Ra8#


def test_forced_mate_stops_at_min_iterations():
    for batch_size in (1, 8):
        sims = _search(MATE_IN_ONE, 512, batch_size, min_iterations=64, kld_patience=1,
                       kld_gain_threshold=1e-5, kld_check_interval=32)
        assert sims <= 64 + batch_size, sims


def test_without_threshold_runs_all_iterations():
    for batch_size in (1, 8):
        assert _search(MATE_IN_ONE, 256, batch_size) == 256


def test_never_exceeds_iterations():
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    sims = _search(start, 128, 8, min_iterations=512, kld_gain_threshold=1e-9, kld_check_interval=32)
    assert sims == 128


def test_patience_needs_consecutive_calm_checks():
    # checks at 32 (no reference yet), 64 (calm 1), 96 (calm 2) -> stop at 96 with patience 2
    for batch_size in (1, 8):
        sims = _search(MATE_IN_ONE, 512, batch_size, min_iterations=64, kld_patience=2,
                       kld_gain_threshold=1e-5, kld_check_interval=32)
        assert 96 <= sims <= 96 + batch_size, sims

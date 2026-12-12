"""Build a value-only supervised dataset from minimal-endgame mating sequences.

Minimal endgames (K vs KQ/KR/KBB/KBN) usually have several equally fast mating
moves, so a single best-move label is arbitrary: their policy is left to RL.
Who wins and how far the mate is, however, is unambiguous, so every position
of every sequence becomes a value target with `policy_mask: false`.

Input: JSON arrays in the mate_in_N format (FEN + Moves ending in checkmate),
e.g. data/minimal_endgames_trajectories_K_vs_*_flipped.json and
data/minimal_endgames_mate_in_*.json. Sequences that are illegal or do not end
in checkmate are dropped. Each position is also added colour-mirrored, and
duplicate positions keep the shortest observed distance to mate (sequences come
from Stockfish play, so distances are upper bounds on the true distance).

Value (side to move's perspective, attacker positive):
  --value-mode outcome : +1 / -1, the same as RL game outcomes.
  --value-mode dtm     : sign * (1 - (1 - floor) * min(plies_to_mate, cap) / cap),
                         so a nearer mate scores higher (1.0 down to `floor`).

Output: JSONL rows {fen, value_target, policy_mask: false, moves_to_mate,
puzzle_id, themes, position_type}. moves_to_mate counts plies, as elsewhere.

Example:
  python download/_7_build_minimal_endgame_value_dataset.py \
      --output data/minimal_endgames_value.jsonl
"""
import argparse
import glob
import json
import os
import sys

import chess

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.training_utils import iter_json_array

DEFAULT_INPUTS = [
    "data/minimal_endgames_trajectories_K_vs_KQ_flipped.json",
    "data/minimal_endgames_trajectories_K_vs_KR_flipped.json",
    "data/minimal_endgames_trajectories_K_vs_KBB_flipped.json",
    "data/minimal_endgames_trajectories_K_vs_KBN_flipped.json",
    "data/minimal_endgames_mate_in_1.json",
    "data/minimal_endgames_mate_in_2.json",
    "data/minimal_endgames_mate_in_3.json",
    "data/minimal_endgames_mate_in_4.json",
    "data/minimal_endgames_mate_in_5.json",
]


def position_key(board: chess.Board) -> str:
    # Piece placement, side to move, castling, en passant: ignore move counters.
    return " ".join(board.fen().split()[:4])


def value_for(plies_to_mate: int, mode: str, floor: float, cap: int) -> float:
    attacker_to_move = plies_to_mate % 2 == 1
    if mode == "outcome":
        magnitude = 1.0
    else:
        magnitude = 1.0 - (1.0 - floor) * min(plies_to_mate, cap) / cap
    return magnitude if attacker_to_move else -magnitude


def material_label(board: chess.Board) -> str:
    """e.g. K_vs_KBN, from the pieces on the board (attacker = side with more material)."""
    def pieces(color):
        order = [chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]
        return "".join(
            chess.piece_symbol(pt).upper() * len(board.pieces(pt, color)) for pt in order
        )
    white, black = pieces(chess.WHITE), pieces(chess.BLACK)
    weak, strong = sorted([white, black], key=len)
    return f"{weak}_vs_{strong}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS, help="JSON arrays (globs allowed).")
    parser.add_argument("--output", default="data/minimal_endgames_value.jsonl")
    parser.add_argument("--value-mode", choices=["dtm", "outcome"], default="dtm")
    parser.add_argument("--dtm-floor", type=float, default=0.5, help="dtm mode: value magnitude at cap plies.")
    parser.add_argument("--dtm-cap", type=int, default=64, help="dtm mode: plies at which the value reaches the floor.")
    parser.add_argument("--no-mirror", action="store_true", help="Do not add colour-mirrored positions.")
    args = parser.parse_args()

    paths = []
    for pattern in args.inputs:
        matches = sorted(glob.glob(pattern))
        if not matches:
            print(f"Warning: no file matches {pattern}")
        paths.extend(matches)

    # key -> (plies_to_mate, fen, puzzle_id, label)
    best: dict[str, tuple[int, str, str, str]] = {}
    sequences = dropped = 0
    for path in paths:
        file_sequences = file_dropped = 0
        for entry in iter_json_array(path):
            fen = entry.get("FEN") or entry.get("fen")
            moves = (entry.get("Moves") or entry.get("moves") or "").split()
            if not fen or not moves:
                file_dropped += 1
                continue
            board = chess.Board(fen)
            positions = []
            ok = True
            for uci in moves:
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    ok = False
                    break
                if not board.is_legal(move):
                    ok = False
                    break
                positions.append(board.copy(stack=False))
                board.push(move)
            if not ok or not board.is_checkmate():
                file_dropped += 1
                continue
            file_sequences += 1
            puzzle_id = entry.get("PuzzleId") or ""
            total = len(positions)
            for ply_index, position in enumerate(positions):
                plies_to_mate = total - ply_index
                variants = [position] if args.no_mirror else [position, position.mirror()]
                for variant in variants:
                    key = position_key(variant)
                    current = best.get(key)
                    if current is None or plies_to_mate < current[0]:
                        best[key] = (plies_to_mate, variant.fen(), puzzle_id, material_label(variant))
        print(f"{os.path.basename(path)}: {file_sequences} sequences, {file_dropped} dropped")
        sequences += file_sequences
        dropped += file_dropped

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    histogram: dict[int, int] = {}
    with open(args.output, "w", encoding="utf-8") as handle:
        for plies_to_mate, fen, puzzle_id, label in best.values():
            histogram[plies_to_mate] = histogram.get(plies_to_mate, 0) + 1
            row = {
                "fen": fen,
                "value_target": round(value_for(plies_to_mate, args.value_mode, args.dtm_floor, args.dtm_cap), 6),
                "policy_mask": False,
                "moves_to_mate": plies_to_mate,
                "source_puzzle_id": puzzle_id,
                "themes": ["minimalMate", "endgame", label],
                "position_type": "minimal_endgame",
            }
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"Sequences used: {sequences}, dropped: {dropped}")
    print(f"Unique positions written: {len(best)} -> {args.output} (value mode: {args.value_mode})")
    buckets = [(1, 1), (2, 5), (6, 15), (16, 31), (32, 63), (64, 10**9)]
    summary = ", ".join(
        f"{lo}-{hi if hi < 10**9 else ''}: {sum(c for p, c in histogram.items() if lo <= p <= hi)}"
        for lo, hi in buckets
    )
    print(f"Positions by plies to mate: {summary}")


if __name__ == "__main__":
    main()

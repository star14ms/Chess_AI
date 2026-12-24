"""Attach real game history to puzzles, so training sees the same history planes as RL.

For every puzzle (color-flipped "_aug" copies skipped: with side-to-move board
orientation they are identical inputs) the original Lichess game is replayed up to
the puzzle position (games come from download/_8_fetch_puzzle_games.py). Each output
row is the raw puzzle plus

  HistoryFEN   : FEN some plies before the puzzle (real castling / move counters)
  HistoryMoves : UCI moves from HistoryFEN to the puzzle position

train_supervised.py replays HistoryMoves before the puzzle moves, so all
`history_steps` frames and the repetition planes hold the real game. The window is
history_steps - 1 plies, extended over the reversible stretch (halfmove clock) so
repetitions are counted like in a full game. "FEN" is replaced by the exact FEN at
the puzzle (real counters). Puzzles whose game is unavailable are dropped.

Output is a JSON array written one puzzle per line (read as raw puzzles).

Usage:
  python download/_9_build_history_dataset.py --games data/lichess_puzzle_games.jsonl \
      data/mate_in_1.json data/mate_in_2.json ... --suffix _history
"""
import argparse
import json
import os
import re
import sys
import time

import chess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.lichess_games import board_at_puzzle, split_game_id  # noqa: E402

GAME_ID_PATTERN = re.compile(r'"PuzzleId":\s*"([^"]+)".*?"GameId":\s*"([^"]+)"')
KEEP_FIELDS = ("PuzzleId", "GameId", "Rating", "Themes")


def iter_puzzles(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip().rstrip(",")
            if line.startswith("{"):
                yield json.loads(line)


def load_games(path, wanted):
    games = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = re.match(r'\{"id":\s*"([^"]+)"', line)
            if not match or match.group(1) not in wanted:
                continue
            try:
                games[match.group(1)] = json.loads(line)
            except json.JSONDecodeError:
                continue
    return games


def history_window(board: chess.Board, history_steps: int) -> int:
    """Plies of history to keep: the frame window plus each frame's reversible stretch."""
    probe = board.copy(stack=True)
    needed = 0
    for depth in range(history_steps):
        needed = max(needed, depth + probe.halfmove_clock)
        if not probe.move_stack:
            break
        probe.pop()
    return min(len(board.move_stack), max(needed, history_steps - 1))


def build(path, games, out_path, history_steps):
    stats = {"puzzles": 0, "aug_skipped": 0, "no_game": 0, "no_match": 0, "bad_moves": 0, "written": 0}
    with open(out_path, "w", encoding="utf-8") as out:
        out.write("[\n")
        first = True
        for entry in iter_puzzles(path):
            if str(entry.get("PuzzleId", "")).endswith("_aug"):
                stats["aug_skipped"] += 1
                continue
            stats["puzzles"] += 1
            gid, ply_hint = split_game_id(entry.get("GameId", ""))
            game = games.get(gid)
            if not game or not game.get("moves"):
                stats["no_game"] += 1
                continue
            board, _ = board_at_puzzle(game, entry["FEN"], ply_hint)
            if board is None:
                stats["no_match"] += 1
                continue
            moves = entry["Moves"].split() if isinstance(entry["Moves"], str) else list(entry["Moves"])
            check = board.copy(stack=False)
            try:
                for uci in moves:
                    move = chess.Move.from_uci(uci)
                    if not check.is_legal(move):
                        raise ValueError(uci)
                    check.push(move)
            except ValueError:
                stats["bad_moves"] += 1
                continue
            keep = history_window(board, history_steps)
            start = board.copy(stack=True)
            for _ in range(keep):
                start.pop()
            row = {k: entry[k] for k in KEEP_FIELDS if k in entry}
            row["FEN"] = board.fen()
            row["Moves"] = " ".join(moves)
            row["HistoryFEN"] = start.fen()
            row["HistoryMoves"] = [m.uci() for m in board.move_stack[len(board.move_stack) - keep:]]
            out.write(("" if first else ",\n") + json.dumps(row, ensure_ascii=True))
            first = False
            stats["written"] += 1
        out.write("\n]\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="raw puzzle files (JSON array, one puzzle per line)")
    parser.add_argument("--games", default="data/lichess_puzzle_games.jsonl")
    parser.add_argument("--out-dir", default=None, help="default: next to each input")
    parser.add_argument("--suffix", default="_history")
    parser.add_argument("--history-steps", type=int, default=8)
    args = parser.parse_args()

    for path in args.inputs:
        started = time.time()
        wanted = set()
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                match = GAME_ID_PATTERN.search(line)
                if match and not match.group(1).endswith("_aug"):
                    wanted.add(split_game_id(match.group(2))[0])
        games = load_games(args.games, wanted)
        stem = os.path.splitext(os.path.basename(path))[0]
        stem = stem[: -len("_flipped")] if stem.endswith("_flipped") else stem
        out_dir = args.out_dir or os.path.dirname(path)
        out_path = os.path.join(out_dir, f"{stem}{args.suffix}.json")
        stats = build(path, games, out_path, args.history_steps)
        print(f"{os.path.basename(path)} -> {out_path}: {stats} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

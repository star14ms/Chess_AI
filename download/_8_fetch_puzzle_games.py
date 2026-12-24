"""Fetch the original Lichess game of every puzzle, so training rows can carry real move history.

Puzzles' GameId is "<game id>#<plies before the puzzle>". Color-flipped augmentations
("_aug") are skipped: with side-to-move board orientation they are identical to the
original. Resumable: games already in the cache file are not fetched again.

An input may carry a cap, "path:N" = only the first N puzzles of that file (file
order, so the selection is the same on every run). Lichess serves ~20-30 games/s,
so the full set (~3.7M games) takes ~40h; a capped run can be extended later by
rerunning without the caps: cached games are skipped and only the rest is fetched.

Usage (capped first pass, then the full set):
  python download/_8_fetch_puzzle_games.py --out data/lichess_puzzle_games.jsonl \
      data/mate_in_5.json data/mate_in_4.json data/mate_in_3.json \
      data/mate_in_2.json:300000 data/mate_in_1.json:300000 data/endgame_without_mate_flipped.json:300000
  python download/_8_fetch_puzzle_games.py --out data/lichess_puzzle_games.jsonl \
      data/mate_in_5.json data/mate_in_4.json data/mate_in_3.json \
      data/mate_in_2.json data/mate_in_1.json data/endgame_without_mate_flipped.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.lichess_games import fetch_games, load_game_cache, split_game_id  # noqa: E402

ID_PATTERN = re.compile(r'"PuzzleId":\s*"([^"]+)".*?"GameId":\s*"([^"]+)"')


def parse_input(spec: str) -> tuple[str, int | None]:
    """"data/mate_in_2.json:300000" -> ("data/mate_in_2.json", 300000); no suffix -> no cap."""
    path, sep, cap = spec.rpartition(":")
    if sep and cap.isdigit() and path:
        return path, int(cap)
    return spec, None


def iter_puzzle_games(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = ID_PATTERN.search(line)
            if not match:
                continue
            puzzle_id, game_id = match.groups()
            if puzzle_id.endswith("_aug"):
                continue
            yield split_game_id(game_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help='puzzle files, fetched in the given order; "path:N" caps a file at its first N puzzles')
    parser.add_argument("--out", default="data/lichess_puzzle_games.jsonl")
    args = parser.parse_args()

    cache = load_game_cache(args.out)
    print(f"cache: {len(cache)} games already in {args.out}", flush=True)
    for spec in args.inputs:
        path, cap = parse_input(spec)
        wanted = {}
        for gid, ply in iter_puzzle_games(path):
            if cap is not None and len(wanted) >= cap and gid not in wanted:
                break
            if gid not in wanted or (ply is not None and (wanted[gid] or 0) < ply):
                wanted[gid] = ply
        todo = sum(1 for gid in wanted if gid not in cache)
        cap_note = f" (first {cap} puzzles)" if cap is not None else ""
        print(f"{os.path.basename(path)}: {len(wanted)} games{cap_note}, {todo} to fetch", flush=True)
        fetch_games(wanted, cache, args.out)
    missing = sum(1 for row in cache.values() if not row.get("moves"))
    print(f"done: {len(cache)} games cached ({missing} unavailable)", flush=True)


if __name__ == "__main__":
    main()

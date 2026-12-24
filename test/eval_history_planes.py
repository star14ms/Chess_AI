"""Does a checkpoint find the right move when the history planes hold the real game?

The observation stacks the current board plus the previous 7 positions
(`env.history_steps=8`). RL self-play and MCTS see the real previous positions;
a board built from a single FEN has no earlier positions. This script scores the
attacker plies of mate puzzles under three inputs:

  fen-only       : board rebuilt from the FEN at that ply (no earlier positions)
  puzzle-history : board reached by playing only the puzzle's own moves
  game-history   : puzzle reached through the original Lichess game, so every history
                   frame is a real earlier position (closest to RL). Needs --game-history.

Game history comes from the rows themselves (HistoryFEN / HistoryMoves written by
download/_9_build_history_dataset.py) or, for plain puzzle files, from the Lichess
API by GameId (only the game id and its moves are cached). Only puzzles in the val
split (same hash as train_supervised.py) are used; with --game-history every mode is
scored on the same puzzles.

Usage:
  PYTHONPATH=. python test/eval_history_planes.py --checkpoint path/to/model.pth \
      --data data/mate_in_1_history.json data/mate_in_2_history.json data/mate_in_3_history.json \
      --game-history
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from types import SimpleNamespace

import chess
import torch
from hydra import compose, initialize_config_dir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import train_supervised as ts  # noqa: E402
from MCTS.training_modules.chess import create_chess_network  # noqa: E402
from utils.lichess_games import board_at_puzzle, fetch_games, load_game_cache, split_game_id  # noqa: E402

MODES = ("fen-only", "puzzle-history", "game-history")


def iter_puzzles(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip().rstrip(",")
            if line.startswith("{"):
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", nargs="+", required=True, help="puzzle files (JSON array, one puzzle per line)")
    parser.add_argument("--puzzles-per-file", type=int, default=300)
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--val-split", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--game-history", action="store_true", help="also score with the real game history")
    parser.add_argument("--game-cache", default=os.path.join(ROOT, "data", "lichess_puzzle_games.jsonl"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--overrides", nargs="*", default=[], help="hydra overrides for the network config")
    args = parser.parse_args()

    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        cfg = compose(config_name="train_supervised", overrides=args.overrides)
    device = torch.device(args.device)
    model = create_chess_network(cfg, device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    model.eval()
    history_steps = cfg.env.history_steps
    action_space = cfg.network.action_space_size
    splitter = SimpleNamespace(val_split=args.val_split, seed=args.seed, split=args.split)

    def in_split(entry):
        return args.split == "all" or ts.MateInOneIterableDataset._entry_matches_split(splitter, entry)

    # 1) pick puzzles
    selected = []  # (file, entry)
    for path in args.data:
        used = 0
        for entry in iter_puzzles(path):
            if used >= args.puzzles_per_file:
                break
            if not in_split(entry) or not (entry.get("Moves") or "").split():
                continue
            if args.game_history and "HistoryFEN" not in entry and (
                str(entry.get("PuzzleId", "")).endswith("_aug") or split_game_id(entry.get("GameId", ""))[1] is None
            ):
                continue  # colour-flipped augmentations have no original game
            selected.append((os.path.basename(path), entry))
            used += 1

    # 2) real game history: from the rows, else from Lichess
    game_boards = {}
    if args.game_history:
        need_api = [e for _, e in selected if "HistoryFEN" not in e]
        cache = load_game_cache(args.game_cache) if need_api else {}
        if need_api:
            fetch_games({split_game_id(e["GameId"])[0]: split_game_id(e["GameId"])[1] for e in need_api}, cache, args.game_cache)
        for idx, (_, entry) in enumerate(selected):
            if "HistoryFEN" in entry:
                board = ts._board_with_history(entry, entry["FEN"], action_space)
                if not board.move_stack:
                    continue
            else:
                gid, ply_hint = split_game_id(entry["GameId"])
                board, _ = board_at_puzzle(
                    cache.get(gid), entry["FEN"], ply_hint,
                    board_factory=lambda fen: ts.create_board_from_fen(fen, action_space),
                )
                if board is None:
                    continue
            game_boards[idx] = board
        print(f"game history found for {len(game_boards)}/{len(selected)} puzzles")
        kept = sorted(game_boards)
        selected = [selected[i] for i in kept]
        game_boards = {new: game_boards[old] for new, old in enumerate(kept)}

    def observe(board):
        return torch.from_numpy(board.get_board_vector(history_steps=history_steps).astype("float32"))

    stats = defaultdict(lambda: [0, 0])
    batch = []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            logits, _ = model(torch.stack([obs for obs, *_ in batch]).to(device))
        for (_, mode, kind, accepted), pred in zip(batch, logits.argmax(1).tolist()):
            stats[(mode, kind)][0] += 1
            stats[(mode, kind)][1] += pred in accepted
        batch.clear()

    # 3) score attacker plies (defender plies are not trained)
    per_file = defaultdict(int)
    for idx, (name, entry) in enumerate(selected):
        per_file[name] += 1
        moves = entry["Moves"].split()
        boards = {"puzzle-history": ts.create_board_from_fen(entry["FEN"], action_space)}
        if idx in game_boards:
            boards["game-history"] = game_boards[idx]
        for ply, uci in enumerate(moves):
            move = chess.Move.from_uci(uci)
            ref = boards["puzzle-history"]
            if ply % 2 == 0:
                moves_to_mate = len(moves) - ply
                action = ref.move_to_action_id(move) - 1
                accepted = {a for a in ts._accepted_actions(ref, action, moves_to_mate, True, action_space).tolist() if a >= 0}
                kind = "mate-move" if moves_to_mate == 1 else "other attacker"
                batch.append((observe(ts.create_board_from_fen(ref.fen(), action_space)), "fen-only", kind, accepted))
                for mode, board in boards.items():
                    batch.append((observe(board), mode, kind, accepted))
                if len(batch) >= args.batch_size:
                    flush()
            for board in boards.values():
                board.push(move)
    flush()

    for name, count in per_file.items():
        print(f"{name}: {count} puzzles ({args.split})")
    print(f"\n{'input':15s} {'plies':15s} {'n':>6s} {'acc':>8s}")
    for mode in MODES:
        for kind in ("mate-move", "other attacker"):
            total, correct = stats[(mode, kind)]
            if total:
                print(f"{mode:15s} {kind:15s} {total:6d} {correct / total * 100:7.2f}%")


if __name__ == "__main__":
    main()

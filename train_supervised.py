import hashlib
import itertools
import json
import math
import os
import time
import random
from dataclasses import dataclass

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data._utils.collate import default_collate
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn, TaskProgressColumn
import matplotlib.pyplot as plt

from chess_gym.chess_custom import LegacyChessBoard, FullyTrackedBoard
from MCTS.training_modules.chess import create_chess_network
from utils.profile_model import profile_model, format_time
from utils.training_utils import (
    iter_csv_rows,
    iter_json_array,
    load_checkpoint,
    save_checkpoint,
    select_device,
    fast_count_json_lines,
    fast_count_jsonl_lines,
)
from utils.dataset_labels import format_dataset_label, truncate_label


class NullProgress:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, exc_tb):
        return False

    def add_task(self, *args, **kwargs):
        return 0

    def reset(self, *args, **kwargs):
        return None

    def update(self, *args, **kwargs):
        return None


class MateInOneDataset(Dataset):
    def __init__(self, cfg, rows):
        self.cfg = cfg
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        obs, action_index = self.rows[idx]
        return torch.from_numpy(obs).float(), torch.tensor(action_index, dtype=torch.long)


SOURCE_LABELS = ("m1", "m2", "m3", "m4", "m5", "m6plus", "endgame")
ROLE_UNKNOWN, ROLE_ATTACKER, ROLE_DEFENDER = 0, 1, 2


@dataclass
class DataSource:
    path: str
    source_type: str  # "json" | "jsonl" | "csv"
    n_entries: int
    samples_per_entry: float
    weight: float | None = None

    @property
    def stem(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]

    @property
    def is_endgame(self) -> bool:
        return "endgame" in self.stem.lower()


class MateInOneIterableDataset(IterableDataset):
    """Streams training positions from several sources.

    Entries are drawn from the sources by a shared schedule: source i
    contributes exactly `entry_quotas[i]` entries per epoch, spread uniformly
    over the epoch. A source whose quota exceeds its size is cycled; a source
    whose quota is smaller starts at a rotating offset so successive epochs
    cover all of it.
    """

    def __init__(
        self,
        cfg,
        sources: list[DataSource],
        split: str,
        val_split: float,
        seed: int,
        max_rows: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        entry_shuffle_buffer: int = 0,
        sample_shuffle_buffer: int = 0,
        entry_quotas: list[int] | None = None,
        skip_value_sources: set[str] | None = None,
    ):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'.")
        self.cfg = cfg
        self.sources = sources
        self.split = split
        self.val_split = val_split
        self.seed = seed
        self.max_rows = max_rows
        self.rank = rank
        self.world_size = world_size
        self.entry_shuffle_buffer = max(0, int(entry_shuffle_buffer or 0))
        self.sample_shuffle_buffer = max(0, int(sample_shuffle_buffer or 0))
        self.entry_quotas = (
            list(entry_quotas) if entry_quotas is not None else [s.n_entries for s in sources]
        )
        # Matches a file stem (e.g. "endgame_without_mate_flipped") or a bucket label ("endgame").
        self.skip_value_sources = set(skip_value_sources or ())
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Change the shuffle order and rotating offsets per epoch. Call before iterating."""
        self.epoch = int(epoch)

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1
        global_worker_id = worker_id + self.rank * num_workers
        samples = self._iter_samples(global_worker_id, num_workers * self.world_size)
        if self.sample_shuffle_buffer > 1:
            # Per-worker RNG: workers hold disjoint shards, so they may shuffle independently.
            sample_rng = random.Random(
                f"{self.seed}:{self.epoch}:{global_worker_id}:sample"
            )
            samples = _shuffle_buffer(samples, self.sample_shuffle_buffer, sample_rng)
        return samples

    def _iter_entries(self):
        """Yield (entry, source_index). Identical on every worker/rank: sharding is by index."""
        rng = random.Random(f"{self.seed}:{self.epoch}:entries")
        cycle = self.split == "train"
        remaining = list(self.entry_quotas)
        iterators = []
        for source, quota in zip(self.sources, remaining):
            start = 0
            if cycle and 0 < quota < source.n_entries:
                start = (self.epoch * quota) % source.n_entries
            iterators.append(_iter_source(source, start))

        def scheduled():
            total = sum(remaining)
            while total > 0:
                pick = rng.randrange(total)
                idx = 0
                while pick >= remaining[idx]:
                    pick -= remaining[idx]
                    idx += 1
                try:
                    entry = next(iterators[idx])
                except StopIteration:
                    entry = None
                    if cycle:
                        iterators[idx] = _iter_source(self.sources[idx], 0)
                        entry = next(iterators[idx], None)
                    if entry is None:  # empty source, or val split exhausted early
                        total -= remaining[idx]
                        remaining[idx] = 0
                        continue
                remaining[idx] -= 1
                total -= 1
                yield entry, idx

        entries = scheduled()
        if self.entry_shuffle_buffer > 1:
            entries = _shuffle_buffer(entries, self.entry_shuffle_buffer, rng)
        return entries

    def _has_value(self, source: DataSource, source_id: torch.Tensor) -> bool:
        if not self.skip_value_sources:
            return True
        if source.stem in self.skip_value_sources:
            return False
        return SOURCE_LABELS[int(source_id)] not in self.skip_value_sources

    def _iter_samples(self, global_worker_id: int, global_num_workers: int):
        max_rows = self.max_rows
        if max_rows is not None and global_num_workers > 1:
            max_rows = math.ceil(max_rows / global_num_workers)

        action_space_size = self.cfg.network.action_space_size
        input_channels = self.cfg.network.input_channels
        history_steps = self.cfg.env.history_steps

        def featurize(board):
            obs = board.get_board_vector(history_steps=history_steps)
            if obs.shape[0] != input_channels:
                raise ValueError(
                    f"Observation channels {obs.shape[0]} != expected {input_channels}. "
                    "Check action_space_size vs input_channels and board type."
                )
            return torch.from_numpy(obs.astype(np.float32, copy=False)).float()

        raw_index = 0
        yielded = 0
        for entry, source_idx in self._iter_entries():
            if not self._entry_matches_split(entry):
                continue
            # Shard only after confirming the entry belongs to this split.
            # This keeps per-rank batch counts more consistent under DDP.
            if raw_index % global_num_workers != global_worker_id:
                raw_index += 1
                continue
            raw_index += 1
            source = self.sources[source_idx]
            source_type = source.source_type

            if _is_processed_entry(entry, source_type):
                processed = _extract_processed_entry(entry, source_type)
                if processed is None:
                    continue
                fen, value_target, policy_mask, policy_uci, themes, source_override, moves_to_mate = processed
                board = create_board_from_fen(fen, action_space_size)
                action_index = 0
                if policy_mask:
                    try:
                        move = chess.Move.from_uci(policy_uci)
                    except ValueError:
                        continue
                    if not board.is_legal(move):
                        continue
                    action_id = board.move_to_action_id(move)
                    if action_id is None or action_id < 1 or action_id > action_space_size:
                        continue
                    action_index = action_id - 1
                if moves_to_mate is not None and moves_to_mate > 0:
                    role = ROLE_ATTACKER if moves_to_mate % 2 == 1 else ROLE_DEFENDER
                else:
                    moves_to_mate, role = None, ROLE_UNKNOWN
                    # Expanded non-mate tactics (_4_build_value_dataset.py) store the ply index.
                    endgame_ply = entry.get("endgame_ply")
                    if isinstance(endgame_ply, int) and endgame_ply >= 0:
                        role = ROLE_ATTACKER if endgame_ply % 2 == 0 else ROLE_DEFENDER
                source_id = _source_id_from_moves_to_mate(
                    moves_to_mate, is_endgame=source.is_endgame
                )
                yield (
                    featurize(board),
                    torch.tensor(action_index, dtype=torch.long),
                    torch.tensor(value_target, dtype=torch.float32),
                    torch.tensor(policy_mask, dtype=torch.bool),
                    source_id,
                    torch.tensor(self._has_value(source, source_id), dtype=torch.bool),
                    _accepted_actions(board, action_index, moves_to_mate, policy_mask, action_space_size),
                    torch.tensor(-1 if moves_to_mate is None else moves_to_mate, dtype=torch.long),
                    torch.tensor(role, dtype=torch.long),
                    themes,
                )
                yielded += 1
                if max_rows is not None and yielded >= max_rows:
                    break
                continue

            fen, moves = _extract_fen_and_moves(entry, source_type)
            if not fen or not moves:
                continue
            themes = _extract_themes(entry, source_type)
            # Non-mate tactics have no distance to mate: their plies are not mate plies.
            is_mate = _is_mate_puzzle(themes)

            board = _board_with_history(entry, fen, action_space_size)
            parsed_moves: list[chess.Move] = []
            temp_board = board.copy(stack=False)
            valid = True
            for uci in moves:
                try:
                    move = chess.Move.from_uci(uci)
                except ValueError:
                    valid = False
                    break
                if not temp_board.is_legal(move):
                    valid = False
                    break
                parsed_moves.append(move)
                temp_board.push(move)
            if not valid:
                continue

            total_plies = len(parsed_moves)
            for ply_index, move in enumerate(parsed_moves):
                action_id = board.move_to_action_id(move)
                if action_id is None or action_id < 1 or action_id > action_space_size:
                    break
                action_index = action_id - 1
                value_target = 1.0 if ply_index % 2 == 0 else -1.0
                role = ROLE_ATTACKER if ply_index % 2 == 0 else ROLE_DEFENDER
                moves_to_mate = total_plies - ply_index if is_mate else None
                source_id = _source_id_from_moves_to_mate(
                    moves_to_mate, is_endgame=source.is_endgame
                )
                yield (
                    featurize(board),
                    torch.tensor(action_index, dtype=torch.long),
                    torch.tensor(value_target, dtype=torch.float32),
                    torch.tensor(True, dtype=torch.bool),
                    source_id,
                    torch.tensor(self._has_value(source, source_id), dtype=torch.bool),
                    _accepted_actions(board, action_index, moves_to_mate, True, action_space_size),
                    torch.tensor(-1 if moves_to_mate is None else moves_to_mate, dtype=torch.long),
                    torch.tensor(role, dtype=torch.long),
                    themes,
                )
                yielded += 1
                if max_rows is not None and yielded >= max_rows:
                    break
                board.push(move)
            if max_rows is not None and yielded >= max_rows:
                break

    def _entry_matches_split(self, entry: dict) -> bool:
        if self.val_split <= 0:
            return self.split == "train"
        if self.val_split >= 1:
            return self.split == "val"
        key = entry.get("PuzzleId") or entry.get("puzzle_id") or entry.get("FEN") or entry.get("fen")
        if not key:
            key = json.dumps(entry, sort_keys=True, ensure_ascii=True)
        digest = hashlib.sha256(f"{self.seed}:{key}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        is_val = bucket < self.val_split
        return is_val if self.split == "val" else not is_val


def create_board_from_fen(fen: str, action_space_size: int):
    if action_space_size == 4672:
        board = LegacyChessBoard(fen)
    else:
        board = FullyTrackedBoard(fen)
    return board



def _board_with_history(entry: dict, fen: str, action_space_size: int):
    """Board at the puzzle `fen`, reached through the real game when the row has history.

    Rows from download/_9_build_history_dataset.py carry HistoryFEN + HistoryMoves; replaying
    them fills the history planes (and repetition counts) like in RL. Rows without history,
    or whose history does not lead to `fen`, start from the FEN alone (history planes zero).
    """
    history_fen = entry.get("HistoryFEN")
    history_moves = entry.get("HistoryMoves")
    if history_fen and history_moves is not None:
        board = create_board_from_fen(history_fen, action_space_size)
        try:
            for uci in history_moves:
                board.push(chess.Move.from_uci(uci))
        except ValueError:
            board = None
        if board is not None and board.fen().split()[:2] == fen.split()[:2]:
            return board
    return create_board_from_fen(fen, action_space_size)


MAX_ACCEPTED_ACTIONS = 16


def _shuffle_buffer(iterable, buffer_size: int, rng: random.Random):
    """Streaming shuffle: keep `buffer_size` items, emit a random one per new item."""
    buffer = []
    for item in iterable:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        idx = rng.randrange(buffer_size)
        yield buffer[idx]
        buffer[idx] = item
    rng.shuffle(buffer)
    yield from buffer


def _accepted_actions(
    board,
    action_index: int,
    moves_to_mate: int | None,
    policy_mask: bool,
    action_space_size: int,
) -> torch.Tensor:
    """Action indices counted as correct for the mate metric, padded with -1.

    For the mating move (moves_to_mate == 1) every legal move that checkmates is
    accepted, since puzzles often have several mates but only one label. For
    other plies only the dataset label is accepted.
    """
    accepted = [action_index] if policy_mask else []
    if policy_mask and moves_to_mate == 1:
        plain = chess.Board(board.fen())
        for move in plain.legal_moves:
            plain.push(move)
            is_mate = plain.is_checkmate()
            plain.pop()
            if not is_mate:
                continue
            action_id = board.move_to_action_id(move)
            if action_id is None or action_id < 1 or action_id > action_space_size:
                continue
            if action_id - 1 not in accepted:
                accepted.append(action_id - 1)
    accepted = accepted[:MAX_ACCEPTED_ACTIONS]
    accepted += [-1] * (MAX_ACCEPTED_ACTIONS - len(accepted))
    return torch.tensor(accepted, dtype=torch.long)


def _is_mate_puzzle(themes: list[str]) -> bool:
    if not themes:  # untagged sources (e.g. mate_in_one.csv) are mate puzzles
        return True
    return any(
        t == "mate" or t == "minimalMate" or t.startswith("mateIn") for t in themes
    )


def _source_type_for_path(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".jsonl"):
        return "jsonl"
    if lower.endswith(".json"):
        return "json"
    return "csv"


def _iter_source(source: DataSource, start: int = 0):
    """Iterate a source's entries from entry index `start` (skipping is cheap)."""
    if source.source_type == "csv":
        return itertools.islice(iter_csv_rows(source.path), start, None)
    return _iter_json_records(source.path, start, json_array=source.source_type == "json")


def _iter_json_records(path: str, start: int, json_array: bool):
    """One JSON object per line (JSONL, or a JSON array written one entry per line)."""
    skipped = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or (json_array and line in ("[", "]")):
                continue
            if skipped < start:
                skipped += 1
                continue
            if json_array:
                line = line.rstrip(",")
            yield json.loads(line)


def _count_entries(path: str, source_type: str) -> int:
    if source_type == "json":
        return fast_count_json_lines(path)
    if source_type == "jsonl":
        return fast_count_jsonl_lines(path)
    return sum(1 for _ in iter_csv_rows(path))


def _estimate_samples_per_entry(path: str, source_type: str, probe: int = 2000) -> float:
    """Average positions yielded per entry: plies for raw puzzles, 1 for processed rows."""
    total = 0
    count = 0
    for entry in itertools.islice(_iter_source(DataSource(path, source_type, 0, 1.0)), probe):
        count += 1
        if _is_processed_entry(entry, source_type):
            total += 1
        else:
            total += len(_extract_fen_and_moves(entry, source_type)[1])
    return total / count if count else 1.0


def _build_sources(data_paths) -> list[DataSource]:
    """data_paths items are a path string or {path: ..., weight: ...}."""
    sources = []
    for item in data_paths:
        if isinstance(item, str):
            path, weight = item, None
        else:
            path, weight = item["path"], item.get("weight")
        source_type = _source_type_for_path(path)
        sources.append(
            DataSource(
                path=path,
                source_type=source_type,
                n_entries=_count_entries(path, source_type),
                samples_per_entry=_estimate_samples_per_entry(path, source_type),
                weight=None if weight is None else float(weight),
            )
        )
    weighted = [s.weight is not None for s in sources]
    if any(weighted) and not all(weighted):
        raise ValueError("Give a weight for every entry of supervised.data_paths, or for none.")
    return sources


def _compute_entry_quotas(
    sources: list[DataSource],
    epoch_samples: int | None,
    max_epoch_repeats: float | None,
) -> list[int]:
    """Entries to draw from each source per (train) epoch.

    Without weights every source is read once per epoch. With weights, a source
    gets weight/sum(weights) of `epoch_samples` training positions (default:
    all positions once), capped at `max_epoch_repeats` passes over the source.
    """
    if sources and sources[0].weight is None:
        return [s.n_entries for s in sources]
    total_weight = sum(s.weight for s in sources)
    if total_weight <= 0:
        raise ValueError("supervised.data_paths weights must sum to a positive value.")
    if not epoch_samples:
        epoch_samples = sum(s.n_entries * s.samples_per_entry for s in sources)
    quotas = []
    for s in sources:
        quota = round(s.weight / total_weight * epoch_samples / max(s.samples_per_entry, 1e-9))
        if max_epoch_repeats:
            quota = min(quota, math.ceil(max_epoch_repeats * s.n_entries))
        quotas.append(int(quota))
    return quotas


def _extract_moves_list(moves_field):
    if not moves_field:
        return []
    if isinstance(moves_field, str):
        tokens = moves_field.split()
    elif isinstance(moves_field, list):
        tokens = [str(t).strip() for t in moves_field if str(t).strip()]
    else:
        return []
    return [token for token in tokens if token]


def _iter_json_lines(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _normalize_themes(themes_field) -> list[str]:
    if not themes_field:
        return []
    if isinstance(themes_field, list):
        return [str(t).strip() for t in themes_field if str(t).strip()]
    if isinstance(themes_field, str):
        return [t for t in themes_field.split() if t.strip()]
    return []


def _is_processed_entry(entry: dict, source_type: str) -> bool:
    if source_type == "jsonl":
        return True
    if not isinstance(entry, dict):
        return False
    return "value_target" in entry or "value" in entry


def _extract_processed_entry(entry: dict, source_type: str):
    fen = entry.get("fen") or entry.get("FEN")
    if not fen:
        return None
    value_target = entry.get("value_target")
    if value_target is None:
        value_target = entry.get("value")
    if value_target is None:
        return None
    if "policy_mask" in entry:
        policy_mask = bool(entry.get("policy_mask", False))
    else:
        policy_mask = True
    policy_uci = entry.get("policy_uci") or entry.get("policy_move") or entry.get("best") or entry.get("move")
    if policy_mask and not policy_uci:
        return None
    if not policy_mask:
        policy_uci = ""
    themes_field = entry.get("themes") or entry.get("Themes")
    themes = _normalize_themes(themes_field)
    moves_to_mate = entry.get("moves_to_mate")
    if moves_to_mate is not None:
        try:
            moves_to_mate = int(moves_to_mate)
        except (TypeError, ValueError):
            moves_to_mate = None
    source_override = entry.get("source_id")
    if source_override is None:
        source_override = entry.get("source_label")
    return fen, float(value_target), policy_mask, policy_uci, themes, source_override, moves_to_mate


def _extract_themes(entry: dict, source_type: str) -> list[str]:
    if source_type == "csv":
        return []
    themes_field = entry.get("Themes") or entry.get("themes")
    return _normalize_themes(themes_field)


def _extract_fen_and_moves(entry: dict, source_type: str):
    if source_type == "csv":
        moves_field = entry.get("moves") or entry.get("best")
        return entry.get("fen"), _extract_moves_list(moves_field)
    fen = entry.get("FEN") or entry.get("fen")
    moves_field = entry.get("Moves") or entry.get("moves")
    moves = _extract_moves_list(moves_field)
    return fen, moves


def _source_id_from_moves_to_mate(
    moves_to_mate: int | None, is_endgame: bool = False
) -> torch.Tensor:
    if is_endgame:
        return torch.tensor(6, dtype=torch.long)
    if moves_to_mate is None:
        return torch.tensor(6, dtype=torch.long)
    try:
        moves_to_mate = int(moves_to_mate)
    except (TypeError, ValueError):
        return torch.tensor(6, dtype=torch.long)
    if moves_to_mate <= 0:
        return torch.tensor(6, dtype=torch.long)
    mate_in = (moves_to_mate + 1) // 2
    if mate_in <= 1:
        return torch.tensor(0, dtype=torch.long)
    if mate_in == 2:
        return torch.tensor(1, dtype=torch.long)
    if mate_in == 3:
        return torch.tensor(2, dtype=torch.long)
    if mate_in == 4:
        return torch.tensor(3, dtype=torch.long)
    if mate_in == 5:
        return torch.tensor(4, dtype=torch.long)
    if mate_in <= 5:
        return torch.tensor(mate_in - 1, dtype=torch.long)
    return torch.tensor(5, dtype=torch.long)


def save_learning_curve(
    train_losses: list[float],
    train_accs: list[float],
    val_losses: list[float],
    val_accs: list[float],
    checkpoint_dir: str,
    theme_metrics_data: list[dict] | None = None,
    ignored_themes: set[str] | None = None,
    theme_plot_include_missing: bool = False,
    per_source_train_loss: dict[str, list[float]] | None = None,
    per_source_train_acc: dict[str, list[float]] | None = None,
    per_source_val_loss: dict[str, list[float]] | None = None,
    per_source_val_acc: dict[str, list[float]] | None = None,
) -> None:
    if not train_losses or not val_losses:
        return
    epochs = list(range(1, len(train_losses) + 1))
    theme_curves = None
    if theme_metrics_data:
        theme_curves = _load_theme_curves(
            theme_metrics_data=theme_metrics_data,
            epochs=epochs,
            ignored_themes=ignored_themes,
            include_missing=theme_plot_include_missing,
        )

    if theme_curves:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes = list(axes)

    if per_source_train_loss and per_source_train_acc:
        labels = list(per_source_train_loss.keys())
        for idx, label in enumerate(labels):
            color = f"C{idx % 10}"
            axes[0].plot(
                epochs,
                per_source_train_loss.get(label, []),
                label=f"{label} (train)",
                color=color,
                linestyle="-",
            )
            if per_source_val_loss and per_source_val_loss.get(label):
                axes[0].plot(
                    epochs,
                    per_source_val_loss.get(label, []),
                    label=f"{label} (val)",
                    color=color,
                    linestyle="--",
                )
            axes[1].plot(
                epochs,
                per_source_train_acc.get(label, []),
                label=f"{label} (train)",
                color=color,
                linestyle="-",
            )
            if per_source_val_acc and per_source_val_acc.get(label):
                axes[1].plot(
                    epochs,
                    per_source_val_acc.get(label, []),
                    label=f"{label} (val)",
                    color=color,
                    linestyle="--",
                )

        axes[0].plot(
            epochs,
            train_losses,
            label="train (overall)",
            color="black",
            linestyle="-",
            linewidth=2,
        )
        axes[0].plot(
            epochs,
            val_losses,
            label="val (overall)",
            color="black",
            linestyle="--",
            linewidth=2,
        )
        axes[1].plot(
            epochs,
            [a * 100 for a in train_accs],
            label="train (overall)",
            color="black",
            linestyle="-",
            linewidth=2,
        )
        axes[1].plot(
            epochs,
            [a * 100 for a in val_accs],
            label="val (overall)",
            color="black",
            linestyle="--",
            linewidth=2,
        )
        axes[0].set_title("Loss by dataset")
        axes[1].set_title("Accuracy by dataset")
    else:
        axes[0].plot(epochs, train_losses, label="train", color="C0", linestyle="-")
        axes[0].plot(epochs, val_losses, label="val", color="C0", linestyle="--")
        axes[0].set_title("Loss")
        axes[1].plot(
            epochs,
            [a * 100 for a in train_accs],
            label="train",
            color="C1",
            linestyle="-",
        )
        axes[1].plot(
            epochs,
            [a * 100 for a in val_accs],
            label="val",
            color="C1",
            linestyle="--",
        )
        axes[1].set_title("Accuracy")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_ylim(0, 3)
    axes[0].legend()

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(50, 100)
    axes[1].legend()

    if theme_curves:
        theme_epochs, top1_5, top6_10 = theme_curves
        _plot_theme_group(
            axes[2],
            theme_epochs,
            top1_5,
            "Theme accuracy (top 1-5 by frequency)",
        )
        _plot_theme_group(
            axes[3],
            theme_epochs,
            top6_10,
            "Theme accuracy (top 6-10 by frequency)",
        )
        theme_mins = []
        for _, train_series, val_series in top1_5 + top6_10:
            for value in train_series + val_series:
                if isinstance(value, float) and math.isfinite(value):
                    theme_mins.append(value)
        if theme_mins:
            min_value = min(theme_mins)
            ymin = max(0.0, min_value - 1.0)
            axes[2].set_ylim(ymin, 100)
            axes[3].set_ylim(ymin, 100)

    fig.tight_layout()
    plot_path = os.path.join(checkpoint_dir, "learning_curve.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # per-source curves are rendered in the main learning_curve plot


def _load_theme_curves(
    *,
    theme_metrics_data: list[dict],
    epochs: list[int],
    ignored_themes: set[str] | None = None,
    include_missing: bool = False,
) -> tuple[list[int], list[tuple[str, list[float], list[float]]], list[tuple[str, list[float], list[float]]]] | None:
    theme_totals: dict[str, int] = {}
    theme_by_split: dict[str, dict[int, dict[str, float]]] = {"train": {}, "val": {}}

    def _process_payload(payload: dict) -> None:
        nonlocal theme_totals, theme_by_split
        split = payload.get("split")
        if split not in theme_by_split:
            return
        epoch = int(payload.get("epoch", 0))
        themes = payload.get("themes") or []
        epoch_map: dict[str, float] = {}
        for entry in themes:
            theme = entry.get("theme")
            total = int(entry.get("total", 0))
            acc = float(entry.get("acc", 0.0))
            if not theme:
                continue
            if ignored_themes and theme in ignored_themes:
                continue
            epoch_map[theme] = acc
            theme_totals[theme] = max(theme_totals.get(theme, 0), total)
        theme_by_split[split][epoch] = epoch_map

    for payload in theme_metrics_data:
        _process_payload(payload)

    if not theme_totals:
        return None

    sorted_themes = sorted(theme_totals.items(), key=lambda item: (-item[1], item[0]))
    top_themes = [name for name, _ in sorted_themes[:10]]
    all_epochs = set()
    for split_map in theme_by_split.values():
        all_epochs.update(split_map.keys())
    theme_epochs = epochs if include_missing else sorted(all_epochs)
    theme_series: list[tuple[str, list[float], list[float]]] = []
    for theme in top_themes:
        train_series = []
        val_series = []
        for epoch in theme_epochs:
            train_series.append(
                theme_by_split["train"].get(epoch, {}).get(theme, float("nan"))
            )
            val_series.append(
                theme_by_split["val"].get(epoch, {}).get(theme, float("nan"))
            )
        theme_series.append((theme, train_series, val_series))

    return theme_epochs, theme_series[:5], theme_series[5:10]


def _plot_theme_group(
    axis: plt.Axes,
    epochs: list[int],
    theme_series: list[tuple[str, list[float], list[float]]],
    title: str,
) -> None:
    for idx, (theme, train_series, val_series) in enumerate(theme_series):
        color = f"C{idx % 10}"
        axis.plot(
            epochs,
            train_series,
            label=f"{theme} (train)",
            color=color,
            linestyle="-",
        )
        axis.plot(
            epochs,
            val_series,
            label=f"{theme} (val)",
            color=color,
            linestyle="--",
        )
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(None, 100)
    if theme_series:
        axis.legend(fontsize=8)


def _update_theme_stats(
    theme_stats: dict, themes_batch: list[list[str]], correct_batch: list[bool]
) -> None:
    for themes, is_correct in zip(themes_batch, correct_batch):
        if not themes:
            continue
        for theme in set(themes):
            stats = theme_stats.setdefault(theme, {"total": 0, "correct": 0})
            stats["total"] += 1
            if is_correct:
                stats["correct"] += 1


def _format_theme_stats(theme_stats: dict) -> list[tuple[str, int, int, float]]:
    rows = []
    for theme, stats in theme_stats.items():
        total = stats["total"]
        correct = stats["correct"]
        acc = (correct / total * 100) if total else 0.0
        rows.append((theme, total, correct, acc))
    rows.sort(key=lambda item: (-item[1], item[0]))
    return rows


MATE_STAT_KEYS = ("atk_total", "atk_exact", "atk_ok", "m1_total", "m1_ok", "def_total", "def_exact")


def _policy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    policy_mask: torch.Tensor,
    role: torch.Tensor,
    defender_weight: float,
):
    """Weighted CE over policy-masked samples; defender plies get `defender_weight`.

    Returns (loss, per_sample_loss over the whole batch).
    """
    per_sample = F.cross_entropy(logits.float(), target, reduction="none")
    weights = policy_mask.float()
    if defender_weight != 1.0:
        is_defender = role == ROLE_DEFENDER
        weights = torch.where(is_defender, weights * defender_weight, weights)
    denom = weights.sum()
    if denom.item() > 0:
        loss = (per_sample * weights).sum() / denom
    else:
        loss = per_sample.sum() * 0.0
    return loss, per_sample


def _scored_mask(policy_mask: torch.Tensor, role: torch.Tensor, defender_weight: float) -> torch.Tensor:
    """Samples counted in accuracy / per-source metrics: policy targets that carry loss weight.

    With defender_policy_weight=0 the defender plies are not trained, so scoring them
    would only add noise to the accuracy curves (they are reported separately as
    "defender exact" in the mate metrics).
    """
    if defender_weight > 0:
        return policy_mask
    return policy_mask & (role != ROLE_DEFENDER)


def _accepted_correct(preds: torch.Tensor, accepted: torch.Tensor) -> torch.Tensor:
    """Prediction matches any accepted move (label, or any legal mate on the mating ply)."""
    return (accepted == preds.unsqueeze(1)).any(dim=1)


def _update_mate_stats(
    stats: dict,
    preds: torch.Tensor,
    target: torch.Tensor,
    accepted: torch.Tensor,
    policy_mask: torch.Tensor,
    moves_to_mate: torch.Tensor,
) -> None:
    """Attacker = side to mate (odd moves_to_mate), defender = even.

    atk_ok / m1_ok count a prediction as correct when it is any accepted move
    (for the mating ply: any legal checkmate), not only the dataset label.
    """
    ok = (accepted == preds.unsqueeze(1)).any(dim=1)
    exact = preds == target
    known = policy_mask & (moves_to_mate > 0)
    atk = known & (moves_to_mate % 2 == 1)
    dfn = known & (moves_to_mate % 2 == 0)
    m1 = known & (moves_to_mate == 1)
    counts = torch.stack([
        atk.sum(), (atk & exact).sum(), (atk & ok).sum(),
        m1.sum(), (m1 & ok).sum(),
        dfn.sum(), (dfn & exact).sum(),
    ]).tolist()
    for key, value in zip(MATE_STAT_KEYS, counts):
        stats[key] += int(value)


def _format_mate_stats(stats: dict) -> str:
    def pct(num, den):
        return f"{stats[num] / stats[den] * 100:.2f}%" if stats[den] else "N/A"
    return (
        f"attacker exact={pct('atk_exact', 'atk_total')} "
        f"attacker ok={pct('atk_ok', 'atk_total')} "
        f"mate-move ok={pct('m1_ok', 'm1_total')} "
        f"defender exact={pct('def_exact', 'def_total')}"
    )


def _collate_with_themes(batch):
    *tensors, themes = zip(*batch)
    collated = default_collate(list(zip(*tensors)))
    return (*collated, list(themes))


def _setup_ddp(rank: int, world_size: int) -> None:
    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def _cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _ddp_even_batches(loader, device: torch.device, enabled: bool):
    """Yield batches while every rank still has one.

    Ranks shard puzzles, not positions, and raw puzzles have 1-10+ positions each, so
    ranks run out of batches at different steps. A rank that leaves the loop early would
    wait in the metric all_reduce while the others wait in the gradient all_reduce (NCCL
    timeout). Stopping all ranks at the shortest one drops at most a few batches.
    """
    if not enabled:
        yield from loader
        return
    iterator = iter(loader)
    while True:
        batch = next(iterator, None)
        flag = torch.tensor(0 if batch is None else 1, device=device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if flag.item() == 0:
            return
        yield batch


def _ddp_all_reduce(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


def _ddp_all_reduce_list(values: list[int], device: torch.device) -> list[int]:
    tensor = torch.tensor(values, device=device, dtype=torch.long)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def _ddp_all_reduce_float_list(values: list[float], device: torch.device) -> list[float]:
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def _ddp_merge_theme_stats(theme_stats: dict, world_size: int) -> dict:
    if not dist.is_initialized():
        return theme_stats
    gathered: list[dict | None] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, theme_stats)
    if dist.get_rank() != 0:
        return {}
    merged: dict[str, dict[str, int]] = {}
    for stats in gathered:
        if not stats:
            continue
        for theme, counts in stats.items():
            entry = merged.setdefault(theme, {"total": 0, "correct": 0})
            entry["total"] += int(counts.get("total", 0))
            entry["correct"] += int(counts.get("correct", 0))
    return merged


def _train_worker(rank: int, world_size: int, cfg: DictConfig) -> None:
    ddp_enabled = world_size > 1
    is_main = rank == 0
    OmegaConf.set_struct(cfg, False)
    supervised_cfg = cfg.supervised
    if ddp_enabled:
        torch.cuda.set_device(rank)
        _setup_ddp(rank, world_size)
        device = torch.device(f"cuda:{rank}")
    else:
        device = select_device(supervised_cfg.device or "auto")

    source_labels = list(SOURCE_LABELS)
    num_sources = len(source_labels)
    skip_value_sources = {s for s in supervised_cfg.skip_value_sources if s}
    per_source_train_loss_history = {label: [] for label in source_labels}
    per_source_train_acc_history = {label: [] for label in source_labels}
    per_source_val_loss_history = {label: [] for label in source_labels}
    per_source_val_acc_history = {label: [] for label in source_labels}

    # Every rank builds the same source list (line counts are deterministic).
    data_sources = _build_sources(supervised_cfg.data_paths)
    entry_quotas = _compute_entry_quotas(
        data_sources,
        supervised_cfg.get("epoch_samples"),
        supervised_cfg.get("max_epoch_repeats"),
    )
    val_split = float(supervised_cfg.val_split)
    train_fraction = 1.0 - min(max(val_split, 0.0), 1.0)
    train_samples_per_source = [
        q * s.samples_per_entry * train_fraction for s, q in zip(data_sources, entry_quotas)
    ]
    total_train_samples = sum(train_samples_per_source)
    if is_main:
        print(
            f"{'source':55s} {'entries':>9s} {'pos/entry':>9s} {'weight':>7s} "
            f"{'epoch entries':>13s} {'passes':>6s} {'share':>6s} value"
        )
        for s, q, n_samples in zip(data_sources, entry_quotas, train_samples_per_source):
            weight = "-" if s.weight is None else f"{s.weight:.3f}"
            passes = q / s.n_entries if s.n_entries else 0.0
            share = n_samples / total_train_samples * 100 if total_train_samples else 0.0
            value = "skip" if s.stem in skip_value_sources else "train"
            print(
                f"{os.path.basename(s.path):55s} {s.n_entries:9d} {s.samples_per_entry:9.2f} "
                f"{weight:>7s} {q:13d} {passes:6.2f} {share:5.1f}% {value}"
            )
        print(
            "(share = fraction of training positions per epoch; passes = epoch entries / source size; "
            "value=skip applies to whole files, bucket labels in skip_value_sources skip by bucket)"
        )

    batch_size = supervised_cfg.batch_size
    val_batch_size = supervised_cfg.val_batch_size if supervised_cfg.val_batch_size is not None else batch_size
    learning_rate = supervised_cfg.learning_rate
    weight_decay = supervised_cfg.weight_decay
    defender_weight = float(supervised_cfg.get("defender_policy_weight", 1.0))
    if supervised_cfg.policy_dropout is not None:
        cfg.network.policy_dropout = float(supervised_cfg.policy_dropout)
    if supervised_cfg.value_dropout is not None:
        cfg.network.value_dropout = float(supervised_cfg.value_dropout)
    train_dataset = MateInOneIterableDataset(
        cfg,
        data_sources,
        split="train",
        val_split=supervised_cfg.val_split,
        seed=supervised_cfg.seed,
        max_rows=supervised_cfg.max_rows,
        rank=rank,
        world_size=world_size,
        entry_shuffle_buffer=supervised_cfg.get("entry_shuffle_buffer", 0),
        sample_shuffle_buffer=supervised_cfg.get("sample_shuffle_buffer", 0),
        entry_quotas=entry_quotas,
        skip_value_sources=skip_value_sources,
    )
    val_dataset = MateInOneIterableDataset(
        cfg,
        data_sources,
        split="val",
        val_split=supervised_cfg.val_split,
        seed=supervised_cfg.seed,
        max_rows=supervised_cfg.max_rows,
        rank=rank,
        world_size=world_size,
        skip_value_sources=skip_value_sources,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=supervised_cfg.num_workers,
        collate_fn=_collate_with_themes,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=supervised_cfg.num_workers,
        collate_fn=_collate_with_themes,
    )

    model = create_chess_network(cfg, device)
    if ddp_enabled:
        model = DDP(model, device_ids=[rank])
    model.train()
    model_ref = model.module if ddp_enabled else model

    if is_main:
        try:
            dummy_input = torch.zeros(
                1,
                cfg.network.input_channels,
                cfg.network.board_size,
                cfg.network.board_size,
                device=device,
            )
            profile_model(model_ref, inputs=(dummy_input,))
        except Exception as exc:
            print(f"Warning: Model profiling failed: {exc}")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
    def _make_scheduler():
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=supervised_cfg.lr_patience,
            factor=supervised_cfg.lr_factor,
        )

    scheduler = _make_scheduler()

    # Use Hydra output dir directly to avoid nested timestamp folders.
    checkpoint_dir = supervised_cfg.checkpoint_dir
    if is_main:
        os.makedirs(checkpoint_dir, exist_ok=True)
    theme_metrics_history: list[dict] = []
    collect_theme_stats = True
    logging_cfg = supervised_cfg.logging
    ignored_themes = {
        t.strip() for t in logging_cfg.theme_ignore if t and t.strip()
    }

    start_epoch = 1
    best_val_loss = float("inf")
    patience_counter = 0
    train_losses: list[float] = []
    train_accs: list[float] = []
    val_losses: list[float] = []
    val_accs: list[float] = []
    if supervised_cfg.resume:
        resume_data = load_checkpoint(
            supervised_cfg.resume, model_ref, optimizer, scheduler, device
        )
        start_epoch = resume_data.get("epoch", 0) + 1
        best_val_loss = resume_data.get("best_val_loss", best_val_loss)
        patience_counter = resume_data.get("patience_counter", patience_counter)
        train_losses = list(resume_data.get("train_losses", train_losses))
        train_accs = list(resume_data.get("train_accs", train_accs))
        val_losses = list(resume_data.get("val_losses", val_losses))
        val_accs = list(resume_data.get("val_accs", val_accs))
        if train_losses and len(train_losses) < start_epoch - 1:
            # Final checkpoints written before the fix stored the requested total
            # (supervised.epochs) instead of the last completed epoch.
            if is_main:
                print(
                    f"Checkpoint epoch={start_epoch - 1} but history has {len(train_losses)} epochs; "
                    f"resuming from epoch {len(train_losses) + 1}."
                )
            start_epoch = len(train_losses) + 1
        resume_per_source_train_loss = resume_data.get("per_source_train_loss")
        resume_per_source_train_acc = resume_data.get("per_source_train_acc")
        resume_per_source_val_loss = resume_data.get("per_source_val_loss")
        resume_per_source_val_acc = resume_data.get("per_source_val_acc")
        if isinstance(resume_per_source_train_loss, dict):
            per_source_train_loss_history = {
                label: list(resume_per_source_train_loss.get(label, []))
                for label in source_labels
            }
        if isinstance(resume_per_source_train_acc, dict):
            per_source_train_acc_history = {
                label: list(resume_per_source_train_acc.get(label, []))
                for label in source_labels
            }
        if isinstance(resume_per_source_val_loss, dict):
            per_source_val_loss_history = {
                label: list(resume_per_source_val_loss.get(label, []))
                for label in source_labels
            }
        if isinstance(resume_per_source_val_acc, dict):
            per_source_val_acc_history = {
                label: list(resume_per_source_val_acc.get(label, []))
                for label in source_labels
            }
        resume_theme_metrics = resume_data.get("theme_metrics")
        if isinstance(resume_theme_metrics, list):
            theme_metrics_history.extend(resume_theme_metrics)
        if is_main:
            print(f"Resumed from {supervised_cfg.resume} (next epoch={start_epoch}).")
        resumed_lr = optimizer.param_groups[0]["lr"]
        if supervised_cfg.get("resume_reset_training_state", False):
            # Keep weights and Adam moments; reset LR, weight decay, scheduler and
            # the early-stop baseline (which belongs to the old dataset's val set).
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
                group["weight_decay"] = weight_decay
            scheduler = _make_scheduler()
            best_val_loss = float("inf")
            patience_counter = 0
            if is_main:
                print(
                    f"Reset training state on resume: lr {resumed_lr:.2e} -> {learning_rate:.2e}, "
                    "scheduler/best_val_loss/patience reset."
                )
        elif is_main and not math.isclose(resumed_lr, learning_rate, rel_tol=1e-6):
            print(
                f"Warning: resumed lr={resumed_lr:.2e} overrides config learning_rate={learning_rate:.2e} "
                f"(best_val_loss={best_val_loss:.4f}, patience={patience_counter}). "
                "Set supervised.resume_reset_training_state=true to start fresh."
            )
        if start_epoch > supervised_cfg.epochs:
            if is_main:
                checkpoint_path = os.path.join(
                    checkpoint_dir,
                    f"model_resumed_epoch_{start_epoch - 1}.pth"
                )
                save_checkpoint(
                    checkpoint_path,
                    model_ref,
                    optimizer,
                    start_epoch - 1,
                    cfg,
                    scheduler=scheduler,
                    best_val_loss=best_val_loss,
                    patience_counter=patience_counter,
                    train_losses=train_losses,
                    train_accs=train_accs,
                    val_losses=val_losses,
                    val_accs=val_accs,
                    per_source_train_loss=per_source_train_loss_history,
                    per_source_train_acc=per_source_train_acc_history,
                    per_source_val_loss=per_source_val_loss_history,
                    per_source_val_acc=per_source_val_acc_history,
                    theme_metrics=theme_metrics_history if collect_theme_stats else None,
                )
            
            if is_main:
                print(
                    f"Checkpoint epoch={start_epoch - 1} exceeds requested epochs={supervised_cfg.epochs}. "
                    "Nothing to train."
                )
            if ddp_enabled:
                _cleanup_ddp()
            return

    # If resuming, per-source history is not stored in checkpoints; pad to match epochs.
    prior_epochs = len(train_losses)
    if prior_epochs:
        for label in source_labels:
            while len(per_source_train_loss_history[label]) < prior_epochs:
                per_source_train_loss_history[label].append(float("nan"))
            while len(per_source_train_acc_history[label]) < prior_epochs:
                per_source_train_acc_history[label].append(float("nan"))
            while len(per_source_val_loss_history[label]) < prior_epochs:
                per_source_val_loss_history[label].append(float("nan"))
            while len(per_source_val_acc_history[label]) < prior_epochs:
                per_source_val_acc_history[label].append(float("nan"))


    if is_main:
        max_rows_label = (
            supervised_cfg.max_rows if supervised_cfg.max_rows is not None else "all"
        )
        joined_paths = ", ".join(os.path.basename(s.path) for s in data_sources)
        print(f"Streaming data from {joined_paths} (max_rows={max_rows_label}).")
        print(
            f"Split: val={supervised_cfg.val_split:.2f} | seed={supervised_cfg.seed}"
        )
        cpu_cores = os.cpu_count() or 0
        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        total_workers = (
            supervised_cfg.num_workers * world_size
            if ddp_enabled
            else supervised_cfg.num_workers
        )
        print(
            "Resources | "
            f"cpu_cores={cpu_cores} gpus={gpus} "
            f"num_workers={supervised_cfg.num_workers} total_workers={total_workers}"
        )
        print(
            f"Training on {device} | batch_size={batch_size}"
            + (f" val_batch_size={val_batch_size}" if val_batch_size != batch_size else "")
            + f" | epochs={supervised_cfg.epochs}"
        )
        if ddp_enabled:
            print(f"DDP enabled | world_size={world_size}")
        if supervised_cfg.amp:
            amp_status = (
                "enabled" if device.type in {"cuda", "mps"} else "disabled (non-CUDA)"
            )
            print(f"AMP: {amp_status}")

    amp_enabled = bool(supervised_cfg.amp and device.type in {"cuda", "mps"})
    amp_device = "cuda" if device.type == "cuda" else "mps"
    scaler = GradScaler(
        amp_device, enabled=supervised_cfg.amp and device.type == "cuda"
    )

    # Position counts are estimates (positions per entry are sampled from each file's head).
    train_count = int(total_train_samples)
    val_count = int(
        sum(s.n_entries * s.samples_per_entry for s in data_sources) * min(max(val_split, 0.0), 1.0)
    )
    if supervised_cfg.max_rows is not None:
        train_count = min(train_count, supervised_cfg.max_rows)
        val_count = min(val_count, supervised_cfg.max_rows)
    train_total = math.ceil(train_count / batch_size) if train_count else 0
    val_total = math.ceil(val_count / val_batch_size) if val_count else 0
    if is_main:
        print(f"Estimated positions | train={train_count} | val={val_count}")
        print(f"Estimated batches   | train={train_total} | val={val_total}")

    progress_columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        TimeElapsedColumn(),
        TextColumn(
            "loss={task.fields[loss]:.4f} "
            "pol={task.fields[pol]:.4f} val={task.fields[val]:.4f} "
            "acc={task.fields[acc]:.2f}%"
        ),
        TextColumn("src={task.fields[src]}"),
    )

    progress_manager = (
        NullProgress()
        if logging_cfg.no_progress or not is_main
        else Progress(*progress_columns, transient=False)
    )
    with progress_manager as progress:
        epoch_task = progress.add_task(
            "Epochs",
            total=supervised_cfg.epochs,
            completed=start_epoch - 1,
            loss=float("nan"),
            pol=float("nan"),
            val=float("nan"),
            acc=float("nan"),
            src="-",
        )
        train_task = progress.add_task(
            "Train",
            total=train_total,
            loss=float("nan"),
            pol=float("nan"),
            val=float("nan"),
            acc=float("nan"),
            src="-",
        )
        val_task = progress.add_task(
            "Val",
            total=val_total,
            loss=float("nan"),
            pol=float("nan"),
            val=float("nan"),
            acc=float("nan"),
            src="-",
        )
        last_val_loss = None
        last_val_acc = None
        total_start_time = time.time()

        for epoch in range(start_epoch, supervised_cfg.epochs + 1):
            epoch_start_time = time.time()
            total_loss = 0.0
            total_samples = 0
            policy_loss_sum = 0.0
            policy_samples = 0
            value_loss_sum = 0.0
            value_samples = 0
            correct = 0
            total = 0
            train_theme_stats: dict[str, dict[str, int]] = {}
            per_source_correct = [0 for _ in range(num_sources)]
            per_source_total = [0 for _ in range(num_sources)]
            per_source_loss_sum = [0.0 for _ in range(num_sources)]
            progress.reset(
                train_task,
                total=train_total,
                completed=0,
                loss=float("nan"),
                pol=float("nan"),
                val=float("nan"),
                acc=float("nan"),
                src="-",
            )
            progress.update(train_task, description=f"Train (epoch {epoch})")
            progress.reset(
                val_task,
                total=val_total,
                completed=0,
                loss=float("nan"),
                pol=float("nan"),
                val=float("nan"),
                acc=float("nan"),
                src="-",
            )
            progress.update(val_task, description="Val")
            train_mate_stats = dict.fromkeys(MATE_STAT_KEYS, 0)
            train_dataset.set_epoch(epoch)
            current_lr = optimizer.param_groups[0]["lr"]
            batch_idx = 0
            for obs, target, value_target, policy_mask, source_ids, has_value, accepted, mtm, role, themes in _ddp_even_batches(train_loader, device, ddp_enabled):
                batch_idx += 1
                obs = obs.to(device)
                target = target.to(device)
                value_target = value_target.to(device)
                policy_mask = policy_mask.to(device)
                source_ids = source_ids.to(device)
                accepted = accepted.to(device)
                mtm = mtm.to(device)
                role = role.to(device)
                has_value = has_value.to(device)
                optimizer.zero_grad()
                with autocast(amp_device, enabled=amp_enabled):
                    logits, value = model(obs)
                    value = value.view(-1)
                    value_mask = has_value
                    if value_mask.any():
                        value_loss = F.mse_loss(value[value_mask], value_target[value_mask])
                    else:
                        value_loss = torch.tensor(0.0, device=device)
                    if policy_mask.any():
                        policy_loss, per_sample_loss = _policy_loss(
                            logits, target, policy_mask, role, defender_weight
                        )
                    else:
                        policy_loss = torch.tensor(0.0, device=device)
                        per_sample_loss = None
                    loss = policy_loss + value_loss
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                batch_size = obs.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
                masked_count = value_mask.sum().item()
                value_loss_sum += value_loss.item() * masked_count
                value_samples += masked_count
                preds = torch.argmax(logits, dim=1)
                _update_mate_stats(train_mate_stats, preds, target, accepted, policy_mask, mtm)
                score_mask = _scored_mask(policy_mask, role, defender_weight)
                if score_mask.any():
                    sample_correct = _accepted_correct(preds, accepted)[score_mask]
                    policy_source_ids = source_ids[score_mask]
                    scored_loss = per_sample_loss[score_mask] if per_sample_loss is not None else None
                    n_scored = int(score_mask.sum().item())
                    correct += sample_correct.sum().item()
                    total += n_scored
                    policy_loss_sum += policy_loss.item() * n_scored
                    policy_samples += n_scored
                    for source_idx in range(num_sources):
                        mask = policy_source_ids == source_idx
                        count = mask.sum().item()
                        if count:
                            per_source_total[source_idx] += count
                            per_source_correct[source_idx] += sample_correct[mask].sum().item()
                            if scored_loss is not None:
                                per_source_loss_sum[source_idx] += scored_loss[mask].sum().item()
                if collect_theme_stats and score_mask.any():
                    score_mask_cpu = score_mask.detach().cpu().tolist()
                    policy_themes = [t for t, keep in zip(themes, score_mask_cpu) if keep]
                    correct_batch = sample_correct.detach().cpu().tolist()
                    _update_theme_stats(train_theme_stats, policy_themes, correct_batch)
                avg_loss = total_loss / max(total_samples, 1)
                avg_policy_loss = policy_loss_sum / max(policy_samples, 1)
                avg_value_loss = value_loss_sum / max(value_samples, 1)
                acc = correct / max(total, 1)
                per_source_train = [
                    f"{label}={per_source_correct[i] / per_source_total[i] * 100:.1f}%"
                    for i, label in enumerate(source_labels)
                    if per_source_total[i] > 0
                ]
                per_source_train_str = " | ".join(per_source_train) if per_source_train else "-"
                progress.update(
                    train_task,
                    advance=1,
                    loss=avg_loss,
                    pol=avg_policy_loss,
                    val=avg_value_loss,
                    acc=acc * 100,
                    src=per_source_train_str,
                )

            epoch_loss_sum = total_loss
            epoch_loss_samples = total_samples
            epoch_policy_loss_sum = policy_loss_sum
            epoch_policy_samples = policy_samples
            epoch_value_loss_sum = value_loss_sum
            epoch_value_samples = value_samples
            epoch_correct = correct
            epoch_total = total
            if ddp_enabled:
                epoch_loss_sum = _ddp_all_reduce(epoch_loss_sum, device)
                epoch_loss_samples = _ddp_all_reduce(epoch_loss_samples, device)
                epoch_policy_loss_sum = _ddp_all_reduce(epoch_policy_loss_sum, device)
                epoch_policy_samples = _ddp_all_reduce(epoch_policy_samples, device)
                epoch_value_loss_sum = _ddp_all_reduce(epoch_value_loss_sum, device)
                epoch_value_samples = _ddp_all_reduce(epoch_value_samples, device)
                epoch_correct = _ddp_all_reduce(epoch_correct, device)
                epoch_total = _ddp_all_reduce(epoch_total, device)
                per_source_correct = _ddp_all_reduce_list(per_source_correct, device)
                per_source_total = _ddp_all_reduce_list(per_source_total, device)
                per_source_loss_sum = _ddp_all_reduce_float_list(
                    per_source_loss_sum, device
                )
                train_mate_stats = dict(zip(
                    MATE_STAT_KEYS,
                    _ddp_all_reduce_list([train_mate_stats[k] for k in MATE_STAT_KEYS], device),
                ))

            avg_loss = epoch_loss_sum / max(epoch_loss_samples, 1)
            avg_policy_loss = epoch_policy_loss_sum / max(epoch_policy_samples, 1)
            avg_value_loss = epoch_value_loss_sum / max(epoch_value_samples, 1)
            acc = epoch_correct / max(epoch_total, 1)
            progress.update(
                epoch_task,
                advance=1,
                loss=avg_loss,
                pol=avg_policy_loss,
                val=avg_value_loss,
                acc=acc * 100,
            )

            model.eval()
            val_loss = 0.0
            val_loss_samples = 0
            val_policy_loss_sum = 0.0
            val_policy_samples = 0
            val_value_loss_sum = 0.0
            val_value_samples = 0
            val_correct = 0
            val_samples = 0
            val_theme_stats: dict[str, dict[str, int]] = {}
            val_per_source_correct = [0 for _ in range(num_sources)]
            val_per_source_total = [0 for _ in range(num_sources)]
            val_per_source_loss_sum = [0.0 for _ in range(num_sources)]
            val_mate_stats = dict.fromkeys(MATE_STAT_KEYS, 0)
            with torch.no_grad():
                for obs, target, value_target, policy_mask, source_ids, has_value, accepted, mtm, role, themes in val_loader:
                    obs = obs.to(device)
                    target = target.to(device)
                    value_target = value_target.to(device)
                    policy_mask = policy_mask.to(device)
                    source_ids = source_ids.to(device)
                    accepted = accepted.to(device)
                    mtm = mtm.to(device)
                    role = role.to(device)
                    has_value = has_value.to(device)
                    with autocast(amp_device, enabled=amp_enabled):
                        logits, value = model(obs)
                        value = value.view(-1)
                        value_mask = has_value
                        if value_mask.any():
                            value_loss = F.mse_loss(
                                value[value_mask], value_target[value_mask]
                            )
                        else:
                            value_loss = torch.tensor(0.0, device=device)
                        if policy_mask.any():
                            policy_loss, per_sample_loss = _policy_loss(
                                logits, target, policy_mask, role, defender_weight
                            )
                        else:
                            policy_loss = torch.tensor(0.0, device=device)
                            per_sample_loss = None
                        loss = policy_loss + value_loss
                    batch_size = obs.size(0)
                    val_loss += loss.item() * batch_size
                    val_loss_samples += batch_size
                    masked_count = value_mask.sum().item()
                    val_value_loss_sum += value_loss.item() * masked_count
                    val_value_samples += masked_count
                    preds = torch.argmax(logits, dim=1)
                    _update_mate_stats(val_mate_stats, preds, target, accepted, policy_mask, mtm)
                    score_mask = _scored_mask(policy_mask, role, defender_weight)
                    if score_mask.any():
                        sample_correct = _accepted_correct(preds, accepted)[score_mask]
                        policy_source_ids = source_ids[score_mask]
                        scored_loss = per_sample_loss[score_mask] if per_sample_loss is not None else None
                        n_scored = int(score_mask.sum().item())
                        val_correct += sample_correct.sum().item()
                        val_samples += n_scored
                        val_policy_loss_sum += policy_loss.item() * n_scored
                        val_policy_samples += n_scored
                        for source_idx in range(num_sources):
                            mask = policy_source_ids == source_idx
                            count = mask.sum().item()
                            if count:
                                val_per_source_total[source_idx] += count
                                val_per_source_correct[source_idx] += sample_correct[mask].sum().item()
                                if scored_loss is not None:
                                    val_per_source_loss_sum[source_idx] += scored_loss[mask].sum().item()
                    if collect_theme_stats and score_mask.any():
                        score_mask_cpu = score_mask.detach().cpu().tolist()
                        policy_themes = [t for t, keep in zip(themes, score_mask_cpu) if keep]
                        correct_batch = sample_correct.detach().cpu().tolist()
                        _update_theme_stats(val_theme_stats, policy_themes, correct_batch)
                    val_avg_loss = val_loss / max(val_loss_samples, 1)
                    val_avg_policy_loss = val_policy_loss_sum / max(val_policy_samples, 1)
                    val_avg_value_loss = val_value_loss_sum / max(val_value_samples, 1)
                    val_acc = val_correct / max(val_samples, 1)
                    per_source_val = [
                        f"{label}={val_per_source_correct[i] / val_per_source_total[i] * 100:.1f}%"
                        for i, label in enumerate(source_labels)
                        if val_per_source_total[i] > 0
                    ]
                    per_source_val_str = " | ".join(per_source_val) if per_source_val else "-"
                    progress.update(
                        val_task,
                        advance=1,
                        loss=val_avg_loss,
                        pol=val_avg_policy_loss,
                        val=val_avg_value_loss,
                        acc=val_acc * 100,
                        src=per_source_val_str,
                    )
            model.train()

            train_losses.append(avg_loss)
            train_accs.append(acc)

            if ddp_enabled:
                val_loss = _ddp_all_reduce(val_loss, device)
                val_loss_samples = _ddp_all_reduce(val_loss_samples, device)
                val_policy_loss_sum = _ddp_all_reduce(val_policy_loss_sum, device)
                val_policy_samples = _ddp_all_reduce(val_policy_samples, device)
                val_value_loss_sum = _ddp_all_reduce(val_value_loss_sum, device)
                val_value_samples = _ddp_all_reduce(val_value_samples, device)
                val_correct = _ddp_all_reduce(val_correct, device)
                val_samples = _ddp_all_reduce(val_samples, device)
                val_per_source_correct = _ddp_all_reduce_list(val_per_source_correct, device)
                val_per_source_total = _ddp_all_reduce_list(val_per_source_total, device)
                val_per_source_loss_sum = _ddp_all_reduce_float_list(
                    val_per_source_loss_sum, device
                )
                val_mate_stats = dict(zip(
                    MATE_STAT_KEYS,
                    _ddp_all_reduce_list([val_mate_stats[k] for k in MATE_STAT_KEYS], device),
                ))
            has_val = val_samples > 0
            if ddp_enabled and collect_theme_stats:
                train_theme_stats = _ddp_merge_theme_stats(train_theme_stats, world_size)
                val_theme_stats = _ddp_merge_theme_stats(val_theme_stats, world_size)
            if has_val:
                val_avg_loss = val_loss / max(val_loss_samples, 1)
                val_avg_policy_loss = val_policy_loss_sum / max(val_policy_samples, 1)
                val_avg_value_loss = val_value_loss_sum / max(val_value_samples, 1)
                val_acc = val_correct / max(val_samples, 1)
                val_losses.append(val_avg_loss)
                val_accs.append(val_acc)
                if is_main:
                    per_source_train = [
                        f"{label}={per_source_correct[i] / per_source_total[i] * 100:.2f}%"
                        for i, label in enumerate(source_labels)
                        if per_source_total[i] > 0
                    ]
                    per_source_val = [
                        f"{label}={val_per_source_correct[i] / val_per_source_total[i] * 100:.2f}%"
                        for i, label in enumerate(source_labels)
                        if val_per_source_total[i] > 0
                    ]
                    per_source_train_str = " | ".join(per_source_train) if per_source_train else "N/A"
                    per_source_val_str = " | ".join(per_source_val) if per_source_val else "N/A"
                    epoch_elapsed = format_time(int(time.time() - epoch_start_time))
                    total_elapsed = format_time(int(time.time() - total_start_time))
                    print(
                        f"Epoch {epoch}/{supervised_cfg.epochs} | "
                        f"train loss={avg_loss:.4f} pol={avg_policy_loss:.4f} val={avg_value_loss:.4f} "
                        f"acc={acc*100:.2f}% | "
                        f"val loss={val_avg_loss:.4f} pol={val_avg_policy_loss:.4f} "
                        f"val={val_avg_value_loss:.4f} acc={val_acc*100:.2f}% | "
                        f"train acc by source: {per_source_train_str} | "
                        f"val acc by source: {per_source_val_str} | "
                        f"lr={current_lr:.2e} | "
                        f"elapsed={epoch_elapsed} total={total_elapsed}"
                    )
                    print(f"  train mate metrics: {_format_mate_stats(train_mate_stats)}")
                    print(f"  val   mate metrics: {_format_mate_stats(val_mate_stats)}")
                scheduler.step(val_avg_loss)
                new_lr = optimizer.param_groups[0]["lr"]
                if is_main and new_lr < current_lr:
                    print(f"  LR reduced by scheduler: {current_lr:.2e} -> {new_lr:.2e}")

                if val_avg_loss < best_val_loss:
                    best_val_loss = val_avg_loss
                    patience_counter = 0
                    if is_main:
                        best_path = os.path.join(checkpoint_dir, "model_best.pth")
                        save_checkpoint(
                            best_path,
                            model_ref,
                            optimizer,
                            epoch,
                            cfg,
                            scheduler=scheduler,
                            best_val_loss=best_val_loss,
                            patience_counter=patience_counter,
                            train_losses=train_losses,
                            train_accs=train_accs,
                            val_losses=val_losses,
                            val_accs=val_accs,
                            per_source_train_loss=per_source_train_loss_history,
                            per_source_train_acc=per_source_train_acc_history,
                            per_source_val_loss=per_source_val_loss_history if has_val else None,
                            per_source_val_acc=per_source_val_acc_history if has_val else None,
                            theme_metrics=theme_metrics_history if collect_theme_stats else None,
                        )
                else:
                    patience_counter += 1
                    if patience_counter >= supervised_cfg.early_stop_patience:
                        if is_main:
                            print(f"Early stopping at epoch {epoch}.")
                        break
            else:
                if is_main:
                    per_source_train = [
                        f"{label}={per_source_correct[i] / per_source_total[i] * 100:.2f}%"
                        for i, label in enumerate(source_labels)
                        if per_source_total[i] > 0
                    ]
                    per_source_train_str = " | ".join(per_source_train) if per_source_train else "N/A"
                    epoch_elapsed = format_time(int(time.time() - epoch_start_time))
                    total_elapsed = format_time(int(time.time() - total_start_time))
                    print(
                        f"Epoch {epoch}/{supervised_cfg.epochs} | "
                        f"train loss={avg_loss:.4f} acc={acc*100:.2f}% | "
                        f"val loss=N/A acc=N/A (no validation batches) | "
                        f"train acc by source: {per_source_train_str} | "
                        f"lr={current_lr:.2e} | "
                        f"elapsed={epoch_elapsed} total={total_elapsed}"
                    )
                    print(f"  train mate metrics: {_format_mate_stats(train_mate_stats)}")

            for i, label in enumerate(source_labels):
                if per_source_total[i] > 0:
                    train_loss_value = per_source_loss_sum[i] / per_source_total[i]
                    train_acc_value = per_source_correct[i] / per_source_total[i] * 100
                else:
                    train_loss_value = float("nan")
                    train_acc_value = float("nan")
                per_source_train_loss_history[label].append(train_loss_value)
                per_source_train_acc_history[label].append(train_acc_value)

                if has_val and val_per_source_total[i] > 0:
                    val_loss_value = val_per_source_loss_sum[i] / val_per_source_total[i]
                    val_acc_value = val_per_source_correct[i] / val_per_source_total[i] * 100
                else:
                    val_loss_value = float("nan")
                    val_acc_value = float("nan")
                per_source_val_loss_history[label].append(val_loss_value)
                per_source_val_acc_history[label].append(val_acc_value)

            last_val_loss = val_avg_loss if has_val else None
            last_val_acc = val_acc if has_val else None
            if is_main and collect_theme_stats:
                train_rows = _format_theme_stats(train_theme_stats)
                theme_metrics_history.append({
                    "epoch": epoch,
                    "split": "train",
                    "themes": [
                        {"theme": t, "total": total, "correct": correct, "acc": acc}
                        for t, total, correct, acc in train_rows
                    ],
                })
                if has_val:
                    val_rows = _format_theme_stats(val_theme_stats)
                    theme_metrics_history.append({
                        "epoch": epoch,
                        "split": "val",
                        "themes": [
                            {"theme": t, "total": total, "correct": correct, "acc": acc}
                            for t, total, correct, acc in val_rows
                        ],
                    })

                min_theme_total = max(0, int(logging_cfg.theme_log_min_total))
                if train_theme_stats:
                    print(f"Theme accuracy (train, total>={min_theme_total}):")
                    for theme, total, correct, acc in _format_theme_stats(train_theme_stats):
                        if theme in ignored_themes:
                            continue
                        if total < min_theme_total:
                            break
                        print(f"- {theme}: {correct}/{total} ({acc:.2f}%)")
                if has_val and val_theme_stats:
                    print(f"Theme accuracy (val, total>={min_theme_total}):")
                    for theme, total, correct, acc in _format_theme_stats(val_theme_stats):
                        if theme in ignored_themes:
                            continue
                        if total < min_theme_total:
                            break
                        print(f"- {theme}: {correct}/{total} ({acc:.2f}%)")
            if (
                supervised_cfg.save_every > 0
                and epoch % supervised_cfg.save_every == 0
                and is_main
            ):
                if has_val:
                    ckpt_filename = (
                        f"model_epoch_{epoch}_val_{val_avg_loss:.4f}_acc_{val_acc*100:.2f}.pth"
                    )
                else:
                    ckpt_filename = f"model_epoch_{epoch}_noval.pth"
                ckpt_path = os.path.join(checkpoint_dir, ckpt_filename)
                save_checkpoint(
                    ckpt_path,
                    model_ref,
                    optimizer,
                    epoch,
                    cfg,
                    scheduler=scheduler,
                    best_val_loss=best_val_loss,
                    patience_counter=patience_counter,
                    train_losses=train_losses,
                    train_accs=train_accs,
                    val_losses=val_losses,
                    val_accs=val_accs,
                    per_source_train_loss=per_source_train_loss_history,
                    per_source_train_acc=per_source_train_acc_history,
                    per_source_val_loss=per_source_val_loss_history if has_val else None,
                    per_source_val_acc=per_source_val_acc_history if has_val else None,
                    theme_metrics=theme_metrics_history if collect_theme_stats else None,
                )

            if is_main:
                save_learning_curve(
                    train_losses,
                    train_accs,
                    val_losses,
                    val_accs,
                    checkpoint_dir,
                    theme_metrics_data=theme_metrics_history if collect_theme_stats else None,
                    ignored_themes=ignored_themes,
                    theme_plot_include_missing=logging_cfg.theme_plot_include_missing,
                    per_source_train_loss=per_source_train_loss_history,
                    per_source_train_acc=per_source_train_acc_history,
                    per_source_val_loss=per_source_val_loss_history if has_val else None,
                    per_source_val_acc=per_source_val_acc_history if has_val else None,
                )
            if supervised_cfg.max_time is not None:
                try:
                    max_time = float(supervised_cfg.max_time)
                except (TypeError, ValueError):
                    max_time = None
                if max_time is not None and max_time > 0:
                    completed_epochs = epoch - start_epoch + 1
                    total_elapsed_seconds = time.time() - total_start_time
                    avg_epoch_seconds = total_elapsed_seconds / max(completed_epochs, 1)
                    stop = total_elapsed_seconds + avg_epoch_seconds > max_time
                    if ddp_enabled:
                        # Per-rank clocks differ slightly; one rank stopping alone would hang the rest.
                        stop = _ddp_all_reduce(float(stop), device) > 0
                    if stop:
                        if is_main:
                            print(
                                "Stopping early to respect max_time="
                                f"{format_time(int(max_time))} "
                                f"(elapsed={format_time(int(total_elapsed_seconds))})."
                            )
                        break

    if is_main:
        if last_val_loss is not None and last_val_acc is not None:
            final_filename = (
                f"model_final_epoch_{epoch}_val_{last_val_loss:.4f}_acc_{last_val_acc*100:.2f}.pth"
            )
        else:
            final_filename = f"model_final_epoch_{epoch}_noval.pth"
        final_path = os.path.join(checkpoint_dir, final_filename)
        save_checkpoint(
            final_path,
            model_ref,
            optimizer,
            epoch,  # last completed epoch (not the requested total), so resume continues from here
            cfg,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            patience_counter=patience_counter,
            train_losses=train_losses,
            train_accs=train_accs,
            val_losses=val_losses,
            val_accs=val_accs,
            per_source_train_loss=per_source_train_loss_history,
            per_source_train_acc=per_source_train_acc_history,
            per_source_val_loss=per_source_val_loss_history if has_val else None,
            per_source_val_acc=per_source_val_acc_history if has_val else None,
            theme_metrics=theme_metrics_history if collect_theme_stats else None,
        )
        print(f"Saved final checkpoint to {final_path}")
        if collect_theme_stats:
            save_learning_curve(
                train_losses,
                train_accs,
                val_losses,
                val_accs,
                checkpoint_dir,
                theme_metrics_data=theme_metrics_history,
                ignored_themes=ignored_themes,
                theme_plot_include_missing=logging_cfg.theme_plot_include_missing,
                per_source_train_loss=per_source_train_loss_history,
                per_source_train_acc=per_source_train_acc_history,
                per_source_val_loss=per_source_val_loss_history if has_val else None,
                per_source_val_acc=per_source_val_acc_history if has_val else None,
            )

    if ddp_enabled:
        _cleanup_ddp()


@hydra.main(config_path="config", config_name="train_supervised", version_base=None)
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    # Resolve Hydra interpolations before spawning workers.
    # DDP subprocesses won't have Hydra's resolver registered.
    OmegaConf.resolve(cfg)
    supervised_cfg = cfg.supervised
    if not supervised_cfg.get("checkpoint_dir") or (isinstance(supervised_cfg.checkpoint_dir, str) and not supervised_cfg.checkpoint_dir.strip()):
        hydra_runtime = HydraConfig.get()
        if hydra_runtime is not None:
            supervised_cfg.checkpoint_dir = hydra_runtime.runtime.output_dir
        else:
            supervised_cfg.checkpoint_dir = "./checkpoints"
    print("Configuration (used hyperparams):\n")
    print(
        OmegaConf.to_yaml(
            OmegaConf.create(
                {
                    "supervised": supervised_cfg,
                    "network": cfg.network,
                    "env": cfg.env,
                }
            )
        )
    )
    if supervised_cfg.num_workers == "auto":
        cpu_cores = os.cpu_count() or 1
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        supervised_cfg.num_workers = min(
            2, max(1, cpu_cores // max(1, num_gpus))
        )
    else:
        try:
            supervised_cfg.num_workers = int(supervised_cfg.num_workers)
        except ValueError as exc:
            raise ValueError("--num-workers must be an int or 'auto'.") from exc
    device_str = supervised_cfg.device or "auto"
    use_ddp = (
        device_str in {"auto", "cuda"}
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
        and supervised_cfg.num_workers > 1
    )
    if use_ddp:
        world_size = torch.cuda.device_count()
        mp.spawn(_train_worker, args=(world_size, cfg), nprocs=world_size, join=True)
    else:
        _train_worker(0, 1, cfg)


if __name__ == "__main__":
    main()

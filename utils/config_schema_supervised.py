from dataclasses import dataclass, field
from typing import Any, Optional, List, Union

from utils.config_schema_rl import Config


@dataclass
class SupervisedLoggingConfig:
    no_progress: bool = False
    theme_log_min_total: int = 100
    theme_ignore: List[str] = field(
        default_factory=lambda: [
            "mate",
            "mateIn1",
            "mateIn2",
            "mateIn3",
            "mateIn4",
            "mateIn5",
            "veryLong",
            "long",
            "short",
            "oneMove",
            "opening",
            "middlegame",
            "endgame",
        ]
    )
    theme_plot_include_missing: bool = False


@dataclass
class SupervisedConfig:
    # Each item is a path, or {path: ..., weight: ...}. With weights (all or none),
    # a source gets weight/sum(weights) of the training positions of an epoch.
    data_paths: List[Any] = field(
        default_factory=lambda: [
            "data/mate_in_1_flipped_expanded.jsonl",
            "data/mate_in_2_flipped_expanded.jsonl",
            "data/mate_in_3_flipped_expanded.jsonl",
            "data/mate_in_4_flipped_expanded.jsonl",
            "data/mate_in_5_flipped_expanded.jsonl",
            "data/endgame_without_mate_flipped.json",
        ]
    )
    epochs: int = 100  # upper bound; max_time usually ends the run
    batch_size: int = 64
    val_batch_size: Optional[int] = None  # Validation batch size; if None, uses batch_size
    learning_rate: float = 1e-4
    policy_dropout: Optional[float] = 0.0  # AlphaZero uses no dropout
    value_dropout: Optional[float] = 0.0
    weight_decay: Optional[float] = 1e-2
    checkpoint_dir: Optional[str] = None  # If null, set to Hydra output_dir in main()
    save_every: int = 1
    num_workers: Union[int, str] = "auto"
    max_rows: Optional[int] = None
    device: str = "auto"
    skip_value_sources: List[str] = field(
        default_factory=lambda: ["endgame_without_mate_flipped"]
    )
    val_split: float = 0.05
    seed: int = 1337
    early_stop_patience: int = 20
    lr_patience: int = 4
    lr_factor: float = 0.5
    resume: Optional[str] = None
    # On resume, reset LR/weight decay to this config, recreate the LR scheduler and
    # clear best_val_loss/patience (use when switching datasets). Weights and Adam
    # moments are still loaded.
    resume_reset_training_state: bool = False
    # Streaming shuffle (train split only). Entry buffer shuffles puzzles (cheap);
    # sample buffer shuffles featurized positions (~30KB each, per worker).
    entry_shuffle_buffer: int = 50000
    sample_shuffle_buffer: int = 4096
    # Training positions per epoch when data_paths has weights (null = every
    # position of every source once). Large sources rotate their start offset so
    # successive epochs cover them; small sources are repeated.
    epoch_samples: Optional[int] = None
    # Cap on passes over one source per epoch, to limit memorising small sources.
    max_epoch_repeats: Optional[float] = 2.0
    # Policy loss weight for defender plies (the side being mated, or the side not
    # making the tactic). Their labels are often one of several equally good moves;
    # 0 drops them from the policy loss.
    defender_policy_weight: float = 1.0
    max_time: Optional[float] = None
    amp: bool = False
    logging: SupervisedLoggingConfig = field(default_factory=SupervisedLoggingConfig)


@dataclass
class SupervisedTrainConfig(Config):
    supervised: SupervisedConfig = field(default_factory=SupervisedConfig)

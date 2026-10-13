"""Load ``config.yaml`` into typed dataclasses.

Every section of the YAML maps to one dataclass. Unknown keys are reported with a
warning (so typos don't silently fall back to defaults) and missing keys use the
dataclass defaults, so a partial config file is fine.
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypeVar

import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass
class PathsConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    licks_dir: str = "data/licks"
    models_dir: str = "models"
    logs_dir: str = "logs"
    results_dir: str = "results"


@dataclass
class TempoConfig:
    bpm: float = 90.0
    beats_per_bar: int = 4


@dataclass
class MidiConfig:
    input_port: Optional[str] = None
    output_port: Optional[str] = None
    virtual_output_name: str = "Duet AI"
    ai_channel: int = 1
    click_channel: int = 10


@dataclass
class ClickConfig:
    enabled: bool = False
    count_in_bars: int = 1
    accent_note: int = 76
    normal_note: int = 77
    accent_velocity: int = 100
    normal_velocity: int = 70
    note_length_s: float = 0.05


@dataclass
class RecordConfig:
    ticks_per_beat: int = 480


@dataclass
class PreprocessConfig:
    min_note_s: float = 0.03
    sustain_threshold: int = 64
    past_cutoff_date: Optional[str] = None
    valid_fraction: float = 0.1
    transpose_min: int = -5
    transpose_max: int = 6
    pitch_min: int = 21
    pitch_max: int = 108
    augment_valid: bool = False
    tail_window: bool = True
    allow_short: bool = True
    time_split: bool = True
    seed: int = 0


@dataclass
class LicksConfig:
    chord_window_s: float = 0.03
    min_len: int = 4
    max_len: int = 6
    subdivisions_per_beat: int = 4
    max_ioi_beats: float = 2.0
    min_past_count: int = 3
    eps: float = 0.5
    closed_only: bool = True
    top_n_print: int = 10


@dataclass
class RemiConfig:
    model_path: str = "models/remi_base"
    maestro_dir: str = "data/maestro"
    n_layer: int = 6
    n_embd: int = 384
    n_head: int = 6
    context: int = 1024


@dataclass
class ModelConfig:
    backend: str = "anticipation"
    base_model: str = "stanford-crfm/music-small-800k"
    device: str = "auto"
    history_s: float = 20.0
    top_p: float = 0.95
    trim_to_tokens: int = 768
    remi: RemiConfig = field(default_factory=RemiConfig)


@dataclass
class FinetuneConfig:
    lora: bool = False
    lr_full: float = 1e-4
    lr_lora: float = 5e-4
    epochs: int = 10
    batch_size: int = 2
    grad_accum: int = 8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    early_stopping_patience: int = 2
    eval_every_epochs: int = 1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    base_mix_path: Optional[str] = None
    base_mix_ratio: float = 0.0
    seed: int = 0


@dataclass
class JamConfig:
    mode: str = "callresponse"
    model: str = "personal"
    partner_label: str = "Partner A"
    history_s: float = 20.0
    top_p: float = 0.95
    gap_beats: float = 1.0
    response_bars: int = 2
    polite: bool = True
    empty_retries: int = 2
    hop_beats: int = 2
    lookahead_beats: int = 4
    lead_beats: int = 1
    pitch_range: Optional[list[int]] = field(default_factory=lambda: [36, 59])
    latency_margin_s: float = 0.05
    lick_prob: float = 0.1
    lick_prob_step: float = 0.05
    lick_min_score: float = 1.5
    lick_top_k: int = 20
    ai_velocity: Optional[int] = None


@dataclass
class EvaluateConfig:
    prompt_s: float = 8.0
    continuation_s: float = 8.0
    n_continuations: int = 20
    prompt_source: str = "both"
    window_bars: int = 8
    cv_folds: int = 5
    ngram_n: int = 8
    seed: int = 0


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    tempo: TempoConfig = field(default_factory=TempoConfig)
    midi: MidiConfig = field(default_factory=MidiConfig)
    click: ClickConfig = field(default_factory=ClickConfig)
    record: RecordConfig = field(default_factory=RecordConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    licks: LicksConfig = field(default_factory=LicksConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    jam: JamConfig = field(default_factory=JamConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)

    def path(self, name: str) -> Path:
        """Resolve a ``paths`` entry; relative paths are taken relative to the repo root."""
        p = Path(getattr(self.paths, name))
        return p if p.is_absolute() else REPO_ROOT / p

    def resolve(self, path: str) -> Path:
        """Resolve any repo-relative path from the config (absolute paths pass through)."""
        p = Path(path)
        return p if p.is_absolute() else REPO_ROOT / p

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


T = TypeVar("T")


def _build(cls: type[T], data: Optional[dict[str, Any]], where: str) -> T:
    """Recursively construct dataclass ``cls`` from a (possibly partial) dict."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"config section '{where}' must be a mapping, got {type(data).__name__}")
    kwargs: dict[str, Any] = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    for key, value in data.items():
        if key not in fields:
            log.warning("Unknown config key '%s.%s' (ignored)", where, key)
            continue
        default = fields[key].default_factory() if fields[key].default_factory is not dataclasses.MISSING else None  # type: ignore[misc]
        if dataclasses.is_dataclass(default):
            kwargs[key] = _build(type(default), value, f"{where}.{key}")
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: Optional[str | Path] = None) -> Config:
    """Load the YAML config at ``path`` (default: repo ``config.yaml``)."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        log.warning("Config file %s not found; using defaults", path)
        return Config()
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return _build(Config, data, "config")


def setup_logging(verbose: bool = False) -> None:
    """Configure root logging for CLIs."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

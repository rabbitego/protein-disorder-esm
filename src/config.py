from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    model_name: str = "facebook/esm2_t6_8M_UR50D"
    max_length: int = 512
    hidden_size: int = 320
    dropout: float = 0.1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 4
    epochs: int = 5


@dataclass
class DataConfig:
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    positive_label: int = 1
    negative_label: int = 0


@dataclass
class EvalConfig:
    threshold: float = 0.5
    metrics: list[str] = field(default_factory=lambda: ["roc_auc", "pr_auc", "mcc"])


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    result_dir: str = "results"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)


DEFAULT_CONFIG = Config()

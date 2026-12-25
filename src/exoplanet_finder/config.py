from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 42
    bins: int = 512
    segment_days: float = 8.0
    train_targets: tuple[str, ...] = (
        "Kepler-10",
        "KIC 757450",
    )
    val_targets: tuple[str, ...] = ("Kepler-22", "KIC 6032981")
    test_targets: tuple[str, ...] = ("Kepler-1649", "KIC 10264660")

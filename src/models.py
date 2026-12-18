"""Domain models for the Steam-stats project."""

from dataclasses import dataclass
from typing import Optional
import math


@dataclass(frozen=True)
class SteamGame:
    """Represents a single game tracked from the Steam Web and Store APIs.

    Invariants:
        - appid must be a positive integer (> 0).
        - name must be a non-empty string after stripping whitespace.
        - current_players must be non-negative (>= 0).
        - num_achievements must be non-negative (>= 0).
        - avg_ach_pct and median_ach_pct, if provided (not None), must lie in [0.0, 100.0].
        - price_usd, if provided (not None), must be non-negative (>= 0.0).
    """

    appid: int
    name: str
    primary_genre: str = "Unknown"
    current_players: int = 0
    num_achievements: int = 0
    avg_ach_pct: Optional[float] = None
    median_ach_pct: Optional[float] = None
    price_usd: Optional[float] = None

    def __post_init__(self) -> None:
        if self.appid <= 0:
            raise ValueError(f"appid must be > 0, got {self.appid}")
        if not self.name or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.current_players < 0:
            raise ValueError(f"current_players must be >= 0, got {self.current_players}")
        if self.num_achievements < 0:
            raise ValueError(f"num_achievements must be >= 0, got {self.num_achievements}")

        for field_name, val in (
            ("avg_ach_pct", self.avg_ach_pct),
            ("median_ach_pct", self.median_ach_pct),
        ):
            if val is not None and not (0.0 <= val <= 100.0):
                raise ValueError(f"{field_name} must be between 0 and 100, got {val}")

        if self.price_usd is not None and self.price_usd < 0.0:
            raise ValueError(f"price_usd must be >= 0, got {self.price_usd}")

    @property
    def is_free(self) -> bool:
        """Returns True if the game is explicitly priced at $0.00."""
        return self.price_usd == 0.0

    @property
    def log_players(self) -> float:
        """Returns log(1 + current_players) for skewed-distribution scaling."""
        return math.log1p(self.current_players)
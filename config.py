from dataclasses import dataclass

from board import GameType


@dataclass(frozen=True, slots=True)
class EngineProfile:
    name: str
    cmd: tuple[str, ...]
    game_type: GameType = GameType.HEX
    is_default: bool = False


def engine_indexes_for_game(profiles: tuple[EngineProfile, ...], game_type: GameType) -> list[int]:
    return [i for i, profile in enumerate(profiles) if profile.game_type == game_type]


def select_engine_index(
    profiles: tuple[EngineProfile, ...], game_type: GameType, requested_name: str | None = None
) -> int:
    indexes = engine_indexes_for_game(profiles, game_type)
    if not indexes:
        raise ValueError(f"Missing [engine.{game_type.value}.<name>] cmd in config.ini")
    requested = (requested_name or "").strip()
    if not requested:
        return max(indexes, key=lambda i: profiles[i].is_default)
    for i in indexes:
        if profiles[i].name == requested:
            return i
    raise ValueError(f"Unknown {game_type.value} CLI engine profile in config.ini: {requested}")


@dataclass(slots=True)
class UiPrefs:
    show_move_numbers: bool = False
    show_elo: bool = False
    board_orientation: str = "flat"

    def toggle_board_orientation(self) -> None:
        self.board_orientation = "diamond" if self.board_orientation == "flat" else "flat"

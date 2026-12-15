from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

from board import Move
from config import EngineProfile, UiPrefs, engine_indexes_for_game
from engine import AnalysisMove
from history_tree import MoveTree, TreeEdit

EditRecord = tuple[TreeEdit, frozenset[Tuple[int, int]]]


@dataclass(frozen=True, slots=True)
class StoneDrag:
    board_rev: int
    index: int
    source: Tuple[int, int]


@dataclass(slots=True)
class CandidateDrag:
    board_rev: int
    source: Tuple[int, int]
    initial: set[Tuple[int, int]]
    last: Optional[Tuple[int, int]] = None


@dataclass(slots=True)
class UiState:
    prefs: UiPrefs
    engine_profiles: tuple[EngineProfile, ...] = ()
    current_engine_idx: int = 0
    drag_candidates: Optional[CandidateDrag] = None
    drag_move: Optional[StoneDrag] = None
    show_help: bool = False
    show_engine_debug: bool = False
    speed_last_t: Optional[float] = None
    speed_last_total: Optional[int] = None
    speed_search_count: Optional[int] = None
    speed_key: Optional[Tuple[bytes, int]] = None
    speed_smoothed_vps: Optional[float] = None
    speed_shown_at: Optional[float] = None
    speed_vps: Optional[float] = None

    def cancel_drags(self) -> None:
        self.drag_move = None
        self.drag_candidates = None

    @property
    def current_engine_name(self) -> Optional[str]:
        if not (0 <= self.current_engine_idx < len(self.engine_profiles)):
            return None
        return self.engine_profiles[self.current_engine_idx].name

    @property
    def has_multiple_engines(self) -> bool:
        if not (0 <= self.current_engine_idx < len(self.engine_profiles)):
            return False
        current_game = self.engine_profiles[self.current_engine_idx].game_type
        return len(engine_indexes_for_game(self.engine_profiles, current_game)) > 1


@dataclass(slots=True)
class CandidateSelection:
    candidates: set[Tuple[int, int]] = field(default_factory=set)
    root_key: Optional[bytes] = None


class AnalysisModeTag(Enum):
    OFF = "off"
    LIVE = "live"


class BatchKind(Enum):
    RAW_NN = "raw_nn"
    TIMED = "timed"


@dataclass(slots=True)
class BatchRun:
    kind: BatchKind
    first_update_at: Optional[float]
    line: tuple[Move, ...]
    expected_rev: int
    raw_pending: bool = False


AnalysisMode = AnalysisModeTag | BatchRun


@dataclass(slots=True)
class AnalysisState:
    candidate_selection: CandidateSelection = field(default_factory=CandidateSelection)
    cache: dict[bytes, list[AnalysisMove]] = field(default_factory=dict)
    root_eval_cache: dict[bytes, float] = field(default_factory=dict)
    last_cache_sig: Optional[tuple] = None
    cache_clear_count: int = 0
    search_count: int = 0
    wide_root_noise: float = 0.04
    mode: AnalysisMode = AnalysisModeTag.OFF

    @property
    def enabled(self) -> bool:
        return self.mode != AnalysisModeTag.OFF


@dataclass(slots=True)
class SessionState:
    pending_size: int
    tree: MoveTree = field(default_factory=MoveTree)
    analysis: AnalysisState = field(default_factory=AnalysisState)
    edit_undo: list[EditRecord] = field(default_factory=list)
    edit_redo: list[EditRecord] = field(default_factory=list)

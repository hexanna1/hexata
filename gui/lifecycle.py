from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional, Sequence, Tuple

from board import Side
from engine import KataHexEngine, RawNNResult
from gui.state import AnalysisModeTag, BatchKind, BatchRun

if TYPE_CHECKING:
    from gui.core import GuiCore


EngineMove = Tuple[Side, Optional[int], Optional[int]]


class EngineLifecycle:
    """Own engine effects; callers install logical state before reconciliation.

    Position changes reconcile immediately on leaving the scope. Callers finish
    installing the tree, board, and selection before any engine commands run.
    """

    def __init__(self, core: GuiCore) -> None:
        self.core = core

    @staticmethod
    def _pause(engine: KataHexEngine) -> None:
        engine.stop_analysis()
        engine.clear_analysis()

    def set_enabled(self, enabled: bool) -> None:
        state = self.core.session.analysis
        if enabled == state.enabled:
            return
        state.mode = AnalysisModeTag.LIVE if enabled else AnalysisModeTag.OFF
        if enabled:
            self.restart()
        else:
            self._pause(self.core.engine)

    def resume_live(self) -> None:
        state = self.core.session.analysis
        if not isinstance(state.mode, BatchRun):
            return
        state.mode = AnalysisModeTag.LIVE
        self.core.engine.cancel_reply_capture()
        self.restart()

    def restart(self) -> None:
        core = self.core
        state = core.session.analysis
        mode = state.mode
        if mode == AnalysisModeTag.OFF:
            return
        state.search_count += 1
        candidates: Sequence[Tuple[int, int]] = sorted(state.candidate_selection.candidates)
        if isinstance(mode, BatchRun):
            core.engine.cancel_reply_capture()
            core.engine.clear_analysis()
            if mode.kind == BatchKind.RAW_NN:
                mode.raw_pending = False
                return
            mode.first_update_at = None
            candidates = ()
        else:
            if candidates:
                core._ensure_candidate_root()
                core.maybe_update_analysis_cache()
            core.engine.clear_analysis()
        side = core.map_side_to_engine(core.current_side())
        moves = [core.map_coords_to_engine(*cell) for cell in candidates]
        core.engine.kata_set_param("analysisWideRootNoise", state.wide_root_noise)
        allow_filters = ((side, moves),) if moves else ()
        core.engine.start_analysis(side, core.analyze_interval_cs, allow_filters)

    def candidates_changed(self) -> None:
        if self.core.is_batch_analysis_active():
            self.resume_live()
        else:
            self.restart()

    def clear_caches(self) -> None:
        core = self.core
        core.engine.clear_cache()
        core.clear_all_cached_analysis()
        self.restart()

    def start_raw_nn(self, run: BatchRun) -> None:
        if not run.raw_pending:
            run.raw_pending = self.core.engine.start_kata_raw_nn(0)

    def poll_raw_nn(self, run: BatchRun) -> Tuple[bool, Optional[RawNNResult]]:
        if not run.raw_pending:
            self.start_raw_nn(run)
            return False, None
        done, raw = self.core.engine.poll_kata_raw_nn()
        if done:
            run.raw_pending = False
        return done, raw

    def _play_moves(self, moves: Sequence[EngineMove]) -> None:
        core = self.core
        for side, col, row in moves:
            core.engine.play(side, col, row)
        if moves and not core.session.analysis.enabled:
            # An engine started through a script may still have pondering enabled.
            core.engine.stop_analysis()

    def _sync_position(
        self, old_moves: Sequence[EngineMove], new_moves: Sequence[EngineMove]
    ) -> None:
        core = self.core
        common = 0
        while common < min(len(old_moves), len(new_moves)) and old_moves[common] == new_moves[common]:
            common += 1
        rewind = len(old_moves) - common
        idle_rewind = 0 < common == len(new_moves) and not core.session.analysis.enabled
        # Each undo reapplies its retained history. Count those moves and the
        # wire commands when comparing it with clearing and replaying the prefix.
        undo_replay = rewind * (len(old_moves) + common - 1) // 2
        if not new_moves or rewind + undo_replay > 1 + 2 * common + idle_rewind:
            core.engine.clear_board()
            self._play_moves(new_moves)
            return
        for _ in range(rewind):
            core.engine.undo()
        self._play_moves(new_moves[common:])

    @contextmanager
    def position_change(self, *, batch: bool = False) -> Iterator[None]:
        """User changes exit batch mode; batch's own changes preserve its run."""
        core = self.core
        state = core.session.analysis
        old_engine = core.engine
        old_size = core.board.n
        old_rev = core.board.rev
        old_moves = core._engine_position_moves()
        old_side = core.map_side_to_engine(core.current_side())
        old_candidates = frozenset(state.candidate_selection.candidates)
        old_mode = state.mode
        yield

        engine_changed = core.engine is not old_engine
        resized = core.board.n != old_size
        position_changed = engine_changed or resized or core.board.rev != old_rev
        new_moves = core._engine_position_moves() if position_changed else old_moves
        if not batch and isinstance(state.mode, BatchRun):
            state.mode = AnalysisModeTag.LIVE
        if position_changed:
            core.check_candidate_root()
        core._ensure_candidate_root()

        mode = state.mode
        mode_changed = mode is not old_mode
        if isinstance(mode, BatchRun):
            mode.expected_rev = core.board.rev
        moves_changed = new_moves != old_moves
        engine_position_changed = engine_changed or resized or moves_changed
        keep_live = (
            position_changed
            and not engine_position_changed
            and mode is AnalysisModeTag.LIVE
            and not mode_changed
            and not (old_candidates or state.candidate_selection.candidates)
            and core.map_side_to_engine(core.current_side()) == old_side
        )
        if engine_changed:
            old_engine.close()
        elif engine_position_changed:
            # The next GTP command stops live analysis. Invalidate our reader
            # before sending it, so late output cannot survive the change.
            core.engine.cancel_reply_capture()
            if resized:
                core.engine.set_board_size(core.board.n)
                if old_moves:
                    # A request matching the NN canvas can leave the board intact.
                    core.engine.clear_board()
                self._play_moves(new_moves)
            else:
                core.engine.clear_analysis()
                self._sync_position(old_moves, new_moves)
        elif mode_changed and isinstance(old_mode, BatchRun):
            core.engine.cancel_reply_capture()

        raw_step = (
            batch
            and mode is old_mode
            and isinstance(mode, BatchRun)
            and mode.kind == BatchKind.RAW_NN
        )
        candidates_changed = state.candidate_selection.candidates != old_candidates
        if raw_step and position_changed and not engine_position_changed:
            # A logical Hex swap sends no position command to stop pondering.
            core.engine.stop_analysis()
        if not raw_step and (mode_changed or (position_changed and not keep_live) or candidates_changed):
            self.restart()

    def replace_engine(self, new_engine: KataHexEngine) -> bool:
        core = self.core
        if new_engine is core.engine:
            return False
        if new_engine.game_type != core.board.game_type:
            new_engine.close()
            return False
        old_engine = core.engine
        core.engine = new_engine
        try:
            self._play_moves(core._engine_position_moves())
        except Exception:
            core.engine = old_engine
            new_engine.close()
            return False
        core.clear_all_cached_analysis()
        old_engine.close()
        if isinstance(core.session.analysis.mode, BatchRun):
            core.session.analysis.mode = AnalysisModeTag.LIVE
        self.restart()
        return True

from __future__ import annotations

import hashlib
import logging
import struct
import time
from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence, Tuple

from board import Move, MoveKind, Side, coord_to_human
from engine import (
    EMPTY_REPORT,
    AnalysisMove,
    AnalysisReport,
    RawNNError,
    engine_swap_transform_active,
    map_coords_to_engine as map_engine_coords,
    map_side_to_engine as map_engine_side,
)
from gui.state import BatchKind, BatchRun

logger = logging.getLogger(__name__)
SLOW_BATCH_SECONDS_PER_POS = 3.0


@dataclass(frozen=True, slots=True)
class AnalysisSnapshot:
    active: List[AnalysisMove]
    candidates: List[AnalysisMove]
    best: Optional[AnalysisMove]

    @property
    def top_move(self) -> Tuple[Optional[Tuple[int, int]], int]:
        if self.best is None:
            return None, 0
        return (self.best.col, self.best.row), self.best.visits or 0


class GuiCoreAnalysisMixin:
    # -------------------- mode and engine mapping --------------------
    def is_batch_analysis_active(self) -> bool:
        return isinstance(self.session.analysis.mode, BatchRun)

    def current_side(self) -> Side:
        return self.board.to_play

    def swap_active(self) -> bool:
        return self.board.swap_active

    def swap_transpose_active(self) -> bool:
        return engine_swap_transform_active(self.board)

    def map_side_to_engine(self, side: Side) -> Side:
        return map_engine_side(side, self.swap_transpose_active())

    def map_coords_to_engine(self, col: int, row: int) -> Tuple[int, int]:
        return map_engine_coords(col, row, self.swap_transpose_active())

    def _live_rows(self, report: AnalysisReport) -> tuple[AnalysisMove, ...]:
        return report.transposed_rows if self.swap_transpose_active() else report.rows

    # -------------------- analysis cache --------------------
    @staticmethod
    def _visits(v: Optional[int]) -> int:
        return 0 if v is None else v

    @staticmethod
    def has_candidate_result(r: AnalysisMove) -> bool:
        return r.winrate is not None and r.visits is not None and r.visits > 0

    @staticmethod
    def _cache_move_token(mv: Move) -> tuple[int, int, int, int]:
        kind = 0
        if mv.kind == MoveKind.PASS:
            kind = 1
        elif mv.kind == MoveKind.SWAP:
            kind = 2
        return (kind, int(mv.side), 0 if mv.col is None else mv.col, 0 if mv.row is None else mv.row)

    def _cache_key_state(self, side: Side):
        h = hashlib.blake2b(digest_size=16)
        h.update(self.board.game_type.value.encode("ascii") + b"\0")
        h.update(struct.pack("<IB", self.board.n, int(side)))
        return h

    def _cache_move_bytes(self, mv: Move) -> bytes:
        return struct.pack("<BBHH", *self._cache_move_token(mv))

    def cache_key_for_applied_moves(self, moves: Sequence[Move]) -> bytes:
        side = Side.RED if not moves else moves[-1].side.other()
        h = self._cache_key_state(side)
        for mv in moves:
            h.update(self._cache_move_bytes(mv))
        return h.digest()

    def _cache_key_states(self):
        return tuple(self._cache_key_state(side) for side in Side)

    def _append_cache_key(self, states, mv: Move) -> bytes:
        token = self._cache_move_bytes(mv)
        for state in states:
            state.update(token)
        return states[int(mv.side.other())].digest()

    def cache_key(self) -> bytes:
        if self._key_rev != self.board.rev:
            self._position_key = self.cache_key_for_applied_moves(self.applied_history())
            self._key_rev = self.board.rev
        return self._position_key

    def clear_all_cached_analysis(self) -> None:
        self.session.analysis.cache.clear()
        self.session.analysis.root_eval_cache.clear()
        self.session.analysis.cache_clear_count += 1
        self.session.analysis.last_cache_sig = None

    def clear_analysis_caches(self) -> None:
        self.lifecycle.clear_caches()

    def _merge_analysis(self, primary: AnalysisMove, secondary: Optional[AnalysisMove]) -> AnalysisMove:
        """Primary supplies display order; deeper visits supplies eval metadata."""
        if secondary is None:
            return primary
        best = primary if self._visits(primary.visits) >= self._visits(secondary.visits) else secondary
        order = primary.order if primary.order is not None else secondary.order
        # Keep eval metadata from the same source row as the displayed visits/winrate.
        return replace(
            primary,
            order=order,
            winrate=best.winrate,
            visits=best.visits,
            prior=best.prior,
            pv=best.pv,
        )

    def _merge_analysis_lists(
        self, primary: Sequence[AnalysisMove], secondary: Sequence[AnalysisMove]
    ) -> List[AnalysisMove]:
        def row_key(r: AnalysisMove) -> tuple[str, int | str, int | None]:
            if r.col is not None and r.row is not None:
                return ("coord", r.col, r.row)
            return ("move", r.move, None)

        secondary_by_key: dict[tuple[str, int | str, int | None], AnalysisMove] = {}
        for r in secondary:
            secondary_by_key[row_key(r)] = r

        merged: List[AnalysisMove] = []
        for r in primary:
            merged.append(self._merge_analysis(r, secondary_by_key.pop(row_key(r), None)))

        merged.extend(secondary_by_key.values())
        return merged

    def _candidate_cache_rows(self, live: Sequence[AnalysisMove]) -> List[AnalysisMove]:
        selected = self.session.analysis.candidate_selection.candidates
        out: List[AnalysisMove] = []
        for r in live:
            if r.col is None or r.row is None or (r.col, r.row) not in selected:
                continue
            if not self.has_candidate_result(r):
                continue
            # Unordered candidate rows can inform display without becoming top moves.
            out.append(replace(r, move=coord_to_human(r.col, r.row), order=None))
        return out

    def _cache_root_eval(self, blue_win: float) -> None:
        side_to_play = self.current_side()
        synthetic_wr = (1.0 - blue_win) if side_to_play == Side.RED else blue_win
        cache_key = self.cache_key()
        if self.session.analysis.root_eval_cache.get(cache_key) == synthetic_wr:
            return
        self.session.analysis.root_eval_cache[cache_key] = synthetic_wr

    def _current_report(self) -> AnalysisReport:
        state = self.session.analysis
        if state.enabled or state.candidate_selection.candidates:
            return self.engine.get_analysis()
        return EMPTY_REPORT

    def maybe_update_analysis_cache(self) -> AnalysisReport:
        state = self.session.analysis
        report = self._current_report()
        if not state.enabled or not report.rows:
            return report

        key = self.cache_key()
        live = self._live_rows(report)
        selected = state.candidate_selection.candidates
        sig = (key, frozenset(selected), live)
        if sig != state.last_cache_sig:
            existing = state.cache.get(key, [])
            if selected:
                rows = self._candidate_cache_rows(live)
                if rows:
                    state.cache[key] = self._merge_analysis_lists(existing, rows)
            else:
                state.cache[key] = self._merge_analysis_lists(live, existing) if existing else list(live)
            state.last_cache_sig = sig
        return report

    # -------------------- analysis loop and controls --------------------
    def tick(self, now: float) -> AnalysisReport:
        run = self.session.analysis.mode
        if isinstance(run, BatchRun):
            if self.board.rev != run.expected_rev:
                self._rebuild_board_from_moves(self.current_path_moves())
                self.cancel_batch_analysis()
            elif self.session.analysis.candidate_selection.candidates:
                self.cancel_batch_analysis()
            elif run.kind == BatchKind.RAW_NN:
                self._step_batch_raw_nn(run)
                return EMPTY_REPORT
        elif self.check_candidate_root():
            self.lifecycle.restart()

        report = self.maybe_update_analysis_cache()
        if report.failed:
            self.set_analysis_enabled(False)
            return EMPTY_REPORT
        run = self.session.analysis.mode
        if isinstance(run, BatchRun) and report.rows:
            if run.first_update_at is None:
                run.first_update_at = now
            elif now - run.first_update_at >= SLOW_BATCH_SECONDS_PER_POS:
                self._advance_batch_position(run)
                return EMPTY_REPORT
        return report

    def toggle_analysis(self) -> None:
        self.set_analysis_enabled(not self.session.analysis.enabled)

    def set_analysis_enabled(self, enabled: bool) -> None:
        self.lifecycle.set_enabled(enabled)

    def set_analysis_wide_root_noise(self, value: float) -> None:
        value = max(0.0, min(2.0, float(value)))
        if abs(self.session.analysis.wide_root_noise - value) < 1e-9:
            return
        self.session.analysis.wide_root_noise = value
        mode = self.session.analysis.mode
        if not isinstance(mode, BatchRun) or mode.kind != BatchKind.RAW_NN:
            self.lifecycle.restart()

    # -------------------- analysis queries --------------------
    def build_analysis_snapshot(self, report: Optional[AnalysisReport] = None) -> AnalysisSnapshot:
        candidate_mode = bool(self.session.analysis.candidate_selection.candidates)
        live = self._live_rows(self._current_report() if report is None else report)
        base = self.session.analysis.cache.get(self.cache_key(), [])
        candidates = self._candidate_analysis(live, base) if candidate_mode else []
        # Cached rows keep display order; candidates can upgrade their eval metadata.
        if candidate_mode:
            active = self._merge_analysis_lists(base, candidates) if base else candidates
        else:
            active = base or list(live)

        best: Optional[AnalysisMove] = None
        for r in candidates if candidate_mode else active:
            if r.col is None or r.row is None or r.order is None:
                continue
            if candidate_mode and not self.has_candidate_result(r):
                continue
            if not self.board.is_empty(r.col, r.row):
                continue
            if best is None or r.order < best.order:
                best = r
        return AnalysisSnapshot(active, candidates, best)

    # -------------------- batch analysis --------------------
    def start_batch_analysis(self, *, fast: bool = False) -> None:
        line = tuple(self.visible_line_moves())
        self._clear_candidate_selection()
        with self.lifecycle.position_change(batch=True):
            # Midline starts at the current ply; a leaf starts at the root.
            if self.current_ply() >= len(line) and self.current_ply():
                self._install_position(self.session.tree, cursor=self.session.tree.root)
            self.session.analysis.mode = BatchRun(
                kind=BatchKind.RAW_NN if fast else BatchKind.TIMED,
                first_update_at=None,
                line=line,
                expected_rev=self.board.rev,
            )

    def finish_batch_analysis(self) -> None:
        self.set_analysis_enabled(False)

    def cancel_batch_analysis(self) -> None:
        self.lifecycle.resume_live()

    def advance_fast_batch_until(self, deadline: float) -> None:
        while (
            isinstance(run := self.session.analysis.mode, BatchRun)
            and run.kind == BatchKind.RAW_NN
            and run.raw_pending
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.engine.wait_for_raw_nn(remaining):
                return
            now = time.monotonic()
            if now >= deadline:
                return
            self.tick(now)

    def _step_batch_raw_nn(self, run: BatchRun) -> None:
        try:
            done, raw = self.lifecycle.poll_raw_nn(run)
            if not done:
                return
            if raw is None:
                self.finish_batch_analysis()
                return
            if raw.white_win is None:
                raise RawNNError("Missing win probability")
        except RawNNError as exc:
            logger.warning("Fast batch analysis failed: %s", exc)
            self.finish_batch_analysis()
            return
        if self.map_side_to_engine(Side.BLUE) == Side.BLUE:
            blue_win = raw.white_win
        else:
            blue_win = 1.0 - raw.white_win
        self._cache_root_eval(blue_win)
        if self._advance_batch_position(run):
            self.lifecycle.start_raw_nn(run)

    def _advance_batch_position(self, run: BatchRun) -> bool:
        next_ply = self.current_ply()
        if next_ply >= len(run.line):
            self.finish_batch_analysis()
            return False
        mv = run.line[next_ply]
        target = self.session.tree.find_child(self.session.tree.cursor, mv)
        if target is None:
            self.cancel_batch_analysis()
            return False
        with self.lifecycle.position_change(batch=True):
            self._install_position(self.session.tree, cursor=target)
        return True

    # -------------------- candidate analysis --------------------
    def add_candidate(self, col: int, row: int) -> None:
        self.update_candidates(add=((col, row),))

    def remove_candidate(self, col: int, row: int) -> None:
        self.update_candidates(remove=((col, row),))

    def update_candidates(
        self,
        *,
        add: Iterable[Tuple[int, int]] = (),
        remove: Iterable[Tuple[int, int]] = (),
    ) -> None:
        selection = self.session.analysis.candidate_selection
        if self.session.analysis.enabled and not self.is_batch_analysis_active():
            self.maybe_update_analysis_cache()
        additions = {cell for cell in add if self.board.is_empty(*cell)} - selection.candidates
        removals = selection.candidates.intersection(remove)
        if not additions and not removals:
            return
        selection.candidates.difference_update(removals)
        selection.candidates.update(additions)
        if selection.candidates:
            self._ensure_candidate_root()
        else:
            self._clear_candidate_selection()
        if additions or not self.is_batch_analysis_active():
            self.lifecycle.candidates_changed()

    def clear_candidates(self) -> None:
        had_candidates = bool(self.session.analysis.candidate_selection.candidates)
        self._clear_candidate_selection()
        if had_candidates and self.session.analysis.enabled and not self.is_batch_analysis_active():
            self.lifecycle.candidates_changed()

    def _candidate_analysis(
        self, live: Sequence[AnalysisMove], cached: List[AnalysisMove]
    ) -> List[AnalysisMove]:
        live_by_cell = {(r.col, r.row): r for r in live}
        cached_by_cell = {(r.col, r.row): r for r in cached}
        selection = self.session.analysis.candidate_selection
        rows: List[Tuple[Tuple[int, int], AnalysisMove]] = []
        for key in selection.candidates:
            source = live_by_cell.get(key)
            cached_row = cached_by_cell.get(key)
            if cached_row is not None:
                source = self._merge_analysis(cached_row, source)
            if source is None:
                col, row = key
                source = AnalysisMove(
                    move=coord_to_human(col, row),
                    order=None,
                    col=col,
                    row=row,
                    winrate=None,
                    visits=None,
                    prior=None,
                    pv=None,
                )
            rows.append((key, source))

        def sort_key(item: Tuple[Tuple[int, int], AnalysisMove]) -> Tuple[int, float, int, int, int]:
            key, source = item
            col, row_ = key
            if source.winrate is None:
                return (1, 0.0, -self._visits(source.visits), col, row_)
            return (0, -source.winrate, -self._visits(source.visits), col, row_)

        rows.sort(key=sort_key)

        out: List[AnalysisMove] = []
        for order, ((col, row), source) in enumerate(rows):
            out.append(replace(source, move=coord_to_human(col, row), order=order, col=col, row=row))
        return out

    def _clear_candidate_selection(self) -> None:
        selection = self.session.analysis.candidate_selection
        selection.candidates.clear()
        selection.root_key = None

    def _ensure_candidate_root(self) -> None:
        selection = self.session.analysis.candidate_selection
        if selection.candidates and selection.root_key is None:
            selection.root_key = self.cache_key()

    def check_candidate_root(self) -> bool:
        selection = self.session.analysis.candidate_selection
        if (
            not selection.candidates
            or selection.root_key is None
            or self.cache_key() == selection.root_key
        ):
            return False
        self._clear_candidate_selection()
        return True

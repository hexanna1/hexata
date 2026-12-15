from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API\..*",
    category=UserWarning,
)

import pygame

from board import Board, GameType
from engine import AnalysisReport, KataHexEngine
from gui.analysis import AnalysisSnapshot
from gui.core import DEFAULT_ANALYZE_INTERVAL_CS, GuiCore
from gui.render import GuiRenderer
from gui.state import StoneDrag

logger = logging.getLogger(__name__)
GAME_TYPES = tuple(GameType)
FRAME_RATE = 60
KEY_REPEAT_DELAY = 0.2
KEY_REPEAT_INTERVAL = 0.033
COMMAND_MODIFIERS = pygame.KMOD_META | pygame.KMOD_GUI | pygame.KMOD_CTRL
SPEED_HALF_LIFE_SECONDS = 1.0
SPEED_DISPLAY_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True, slots=True)
class EngineProfile:
    name: str
    cmd: tuple[str, ...]
    game_type: GameType = GameType.HEX
    is_default: bool = False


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
        return sum(1 for profile in self.engine_profiles if profile.game_type == current_game) > 1


@dataclass(slots=True)
class UiPrefs:
    show_move_numbers: bool = False
    show_elo: bool = False
    board_orientation: str = "flat"

    def toggle_board_orientation(self) -> None:
        self.board_orientation = "diamond" if self.board_orientation == "flat" else "flat"


def load_position_text(text: str, *, core: GuiCore, on_success: Callable[[], None]) -> bool:
    errors = []
    for load in (core.load_hexworld_text, core.load_hexata_format, core.load_flexible_move_format):
        error = load(text)
        if error is None:
            on_success()
            return True
        errors.append(error)
    for error in errors:
        logger.info("%s", error)
    return False


def load_alternate_y_move_text(text: str, *, core: GuiCore, on_success: Callable[[], None]) -> bool:
    alternate_y_error = core.load_alternate_y_move_format(text)
    if alternate_y_error is None:
        on_success()
        return True
    logger.info("%s", alternate_y_error)
    return False


def _engine_indexes_for_game(ui: UiState, game_type: GameType) -> list[int]:
    return [
        i
        for i, profile in enumerate(ui.engine_profiles)
        if profile.game_type == game_type
    ]


def _default_engine_index(ui: UiState, game_type: GameType) -> Optional[int]:
    indexes = _engine_indexes_for_game(ui, game_type)
    if not indexes:
        return None
    for i in indexes:
        if ui.engine_profiles[i].is_default:
            return i
    return indexes[0]


def _reset_engine_speed(ui: UiState) -> None:
    ui.speed_last_t = None
    ui.speed_last_total = None
    ui.speed_smoothed_vps = None
    ui.speed_shown_at = None
    ui.speed_vps = None
    ui.speed_key = None


def _update_engine_speed(core: GuiCore, ui: UiState, now: float, report: AnalysisReport) -> None:
    state = core.session.analysis
    key = (core.cache_key(), state.cache_clear_count)
    if ui.speed_key != key:
        _reset_engine_speed(ui)
        ui.speed_key = key
    if not state.enabled or ui.speed_search_count != state.search_count:
        ui.speed_last_t = ui.speed_last_total = None
        ui.speed_search_count = state.search_count
    if not state.enabled:
        return
    total, reported_at = report.visits, report.reported_at
    if reported_at is not None and reported_at != ui.speed_last_t:
        if ui.speed_last_t is not None:
            elapsed = reported_at - ui.speed_last_t
            rate = max(0, total - (ui.speed_last_total or 0)) / elapsed
            blend = 1 - 2 ** (-elapsed / SPEED_HALF_LIFE_SECONDS)
            average = ui.speed_smoothed_vps
            ui.speed_smoothed_vps = rate if average is None else average + blend * (rate - average)
        ui.speed_last_t, ui.speed_last_total = reported_at, total
    if ui.speed_smoothed_vps is not None and (
        ui.speed_shown_at is None or now - ui.speed_shown_at >= SPEED_DISPLAY_INTERVAL_SECONDS
    ):
        ui.speed_vps = ui.speed_smoothed_vps
        ui.speed_shown_at = now


def _start_engine(profile: EngineProfile, *, board_size: int, engine_echo: bool) -> KataHexEngine:
    return KataHexEngine(
        board_size=board_size,
        cmd=list(profile.cmd),
        game_type=profile.game_type,
        engine_echo=engine_echo,
        suppress_stderr=True,
    )


def _switch_engine_profile(
    core: GuiCore,
    ui: UiState,
    *,
    profile_idx: int,
    engine_echo: bool,
) -> bool:
    profile = ui.engine_profiles[profile_idx]
    try:
        new_engine = _start_engine(
            profile,
            board_size=core.board.n,
            engine_echo=engine_echo,
        )
    except (OSError, RuntimeError) as exc:
        logger.warning("Engine switch to %s failed: %s", profile.name, exc)
        return False

    install = core.replace_engine if profile.game_type == core.board.game_type else core.switch_game_type
    if not install(new_engine):
        return False

    ui.current_engine_idx = profile_idx
    _reset_engine_speed(ui)
    # Runtime engine cycling is session-only; the configured per-game default
    # remains the startup engine instead of being rewritten from the GUI.
    return True


def cycle_engine_profile(
    core: GuiCore,
    ui: UiState,
    *,
    direction: int = 1,
    engine_echo: bool,
) -> bool:
    if direction not in (-1, 1):
        raise ValueError(f"Invalid engine cycle direction: {direction}")
    indexes = _engine_indexes_for_game(ui, core.board.game_type)
    if len(indexes) <= 1:
        return False

    if ui.current_engine_idx in indexes:
        current_pos = indexes.index(ui.current_engine_idx)
        candidates = [
            indexes[(current_pos + direction * offset) % len(indexes)]
            for offset in range(1, len(indexes))
        ]
    else:
        candidates = indexes[::direction]
    for next_idx in candidates:
        if _switch_engine_profile(
            core,
            ui,
            profile_idx=next_idx,
            engine_echo=engine_echo,
        ):
            return True
    return False


def switch_game_type(core: GuiCore, ui: UiState, game_type: GameType, *, engine_echo: bool) -> bool:
    if game_type == core.board.game_type:
        return False
    profile_idx = _default_engine_index(ui, game_type)
    if profile_idx is None:
        logger.warning("No engine configured for %s", game_type.value)
        return False
    return _switch_engine_profile(core, ui, profile_idx=profile_idx, engine_echo=engine_echo)


def next_configured_game_type(core: GuiCore, ui: UiState) -> Optional[GameType]:
    current_idx = GAME_TYPES.index(core.board.game_type)
    for offset in range(1, len(GAME_TYPES)):
        game_type = GAME_TYPES[(current_idx + offset) % len(GAME_TYPES)]
        if _default_engine_index(ui, game_type) is not None:
            return game_type
    return None


class Clipboard:
    def __init__(self) -> None:
        try:
            pygame.scrap.init()
            pygame.scrap.set_mode(pygame.SCRAP_CLIPBOARD)
            self.available = True
        except (pygame.error, NotImplementedError):
            self.available = False

    def read(self) -> str:
        if self.available:
            try:
                raw = pygame.scrap.get(pygame.SCRAP_TEXT)
            except (pygame.error, NotImplementedError):
                raw = None
            if raw:
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                return text.split("\x00", 1)[0].strip()
        if sys.platform == "darwin":
            try:
                return subprocess.run(["pbpaste"], capture_output=True, text=True).stdout.strip()
            except (OSError, UnicodeError):
                pass
        return ""

    def write(self, text: str) -> None:
        if self.available:
            try:
                pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
                return
            except (pygame.error, NotImplementedError):
                pass
        if sys.platform == "darwin":
            try:
                subprocess.run(["pbcopy"], input=text, text=True, capture_output=True)
            except (OSError, UnicodeError):
                pass


@dataclass(slots=True)
class GuiController:
    core: GuiCore
    renderer: GuiRenderer
    ui: UiState
    engine_echo: bool
    clipboard: Clipboard = field(default_factory=Clipboard)
    running: bool = True
    held_key: Optional[pygame.event.Event] = None
    repeat_at: float = 0.0
    previous_frame: Optional[tuple] = None
    displayed_analysis: Optional[AnalysisSnapshot] = None
    displayed_position: Optional[tuple] = None

    def save_screenshot(self) -> None:
        shots_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        pygame.image.save(self.renderer.screen, os.path.join(shots_dir, f"hexata-{stamp}.png"))

    def relayout(self) -> None:
        self.ui.cancel_drags()
        self.renderer.apply_window_size(*pygame.display.get_window_size())

    def paste(self, alternate_y: bool) -> None:
        text = self.clipboard.read()
        if text:
            load = load_alternate_y_move_text if alternate_y else load_position_text
            load(text, core=self.core, on_success=self.relayout)

    def cell_at(self, pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        return self.renderer.pixel_to_cell(*self.renderer.window_to_surface_pos(pos))

    def analysis_position(self) -> tuple:
        state = self.core.session.analysis
        return self.core.board.rev, state.cache_clear_count, frozenset(state.candidate_selection.candidates)

    def play_best(self) -> None:
        analysis = self.displayed_analysis
        if analysis is None or self.displayed_position != self.analysis_position():
            analysis = self.core.build_analysis_snapshot()
        pv = self.renderer.get_display_pv(self.cell_at(pygame.mouse.get_pos()), analysis)
        if self.renderer.should_show_pv(pv):
            self.core.try_play_moves(pv)
        elif analysis.best is not None:
            self.core.try_play_move(analysis.best.col, analysis.best.row)

    def step_awrn(self, direction: int) -> None:
        steps = (0.00, 0.01, 0.02, 0.04, 0.10, 0.20, 0.50, 1.00, 2.00)
        current = self.core.session.analysis.wide_root_noise
        index = min(range(len(steps)), key=lambda i: abs(steps[i] - current))
        self.core.set_analysis_wide_root_noise(steps[max(0, min(index + direction, len(steps) - 1))])

    def handle_keydown(self, ev: pygame.event.Event) -> bool:
        """Run the shortcut and return whether it repeats while held."""
        core, ui = self.core, self.ui
        key, ch = ev.key, ev.unicode
        has_ctrl = bool(ev.mod & COMMAND_MODIFIERS)
        has_shift = bool(ev.mod & pygame.KMOD_SHIFT)
        if ch == "?":
            ui.show_help = not ui.show_help
        elif key == pygame.K_ESCAPE or (key == pygame.K_d and ev.mod & pygame.KMOD_CTRL):
            self.running = False
        elif key == pygame.K_d:
            ui.show_engine_debug = not ui.show_engine_debug
        elif key == pygame.K_m:
            ui.prefs.show_move_numbers = not ui.prefs.show_move_numbers
        elif key == pygame.K_SPACE:
            core.toggle_analysis()
        elif key == pygame.K_b and has_shift:
            if not core.is_batch_analysis_active():
                core.start_batch_analysis(fast=not has_ctrl)
        elif key == pygame.K_e and has_shift:
            cycle_engine_profile(core, ui, direction=-1 if has_ctrl else 1, engine_echo=self.engine_echo)
        elif key == pygame.K_e:
            ui.prefs.show_elo = not ui.prefs.show_elo
        elif key == pygame.K_o and has_shift and not has_ctrl:
            ui.cancel_drags()
            ui.prefs.toggle_board_orientation()
            self.renderer.set_board_orientation(ui.prefs.board_orientation)
        elif key == pygame.K_g and has_shift and not has_ctrl:
            game = next_configured_game_type(core, ui)
            if game is not None and switch_game_type(core, ui, game, engine_echo=self.engine_echo):
                self.relayout()
        elif key == pygame.K_n and has_shift and not has_ctrl:
            core.new_game()
        elif key == pygame.K_v and has_ctrl:
            self.paste(alternate_y=has_shift)
        elif key == pygame.K_c and has_ctrl:
            self.clipboard.write(core.build_hexata_format() if has_shift else core.build_hexworld_url())
        elif key == pygame.K_c and has_shift:
            core.clear_analysis_caches()
        elif key == pygame.K_s:
            if has_ctrl:
                self.save_screenshot()
            else:
                core.try_swap_move()
        elif key == pygame.K_x and has_shift:
            core.clear_candidates()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if core.apply_pending_size():
                self.relayout()
        elif key == pygame.K_f:
            core.go_first()
        elif key == pygame.K_l:
            core.go_last()
        else:
            return self.repeatable_shortcut(key, ch, has_ctrl, has_shift)
        return False

    def repeatable_shortcut(self, key: int, ch: str, has_ctrl: bool, has_shift: bool) -> bool:
        core = self.core
        if key == pygame.K_p and has_shift and not has_ctrl:
            core.try_pass_move()
        elif has_ctrl and (key == pygame.K_y or (has_shift and key == pygame.K_z)):
            core.redo_edit()
        elif has_ctrl and key == pygame.K_z:
            core.undo_edit()
        elif key in (pygame.K_p, pygame.K_UP):
            core.step_back_n(10 if has_ctrl else 1)
        elif key in (pygame.K_n, pygame.K_DOWN):
            core.step_forward_n(10 if has_ctrl else 1)
        elif key in (pygame.K_LEFT, pygame.K_RIGHT):
            direction = -1 if key == pygame.K_LEFT else 1
            if has_shift:
                core.shift_branch(direction)
            else:
                core.go_sibling(direction)
        elif key in (pygame.K_DELETE, pygame.K_BACKSPACE):
            core.delete_tail()
        elif ch == ",":
            self.play_best()
        elif ch in ("+", "=", "-", "_"):
            core.adjust_pending_size(1 if ch in ("+", "=") else -1)
        elif ch in ("[", "]"):
            self.step_awrn(-1 if ch == "[" else 1)
        else:
            return False
        return True

    def handle_mouse_down(self, ev: pygame.event.Event) -> None:
        core, ui = self.core, self.ui
        if ev.button == 1:
            renderer = self.renderer
            mx, my = renderer.window_to_surface_pos(ev.pos)
            node = renderer.movelist_node_at(mx, my, ui)
            if node is not None:
                core.go_to_node(node)
                return
            graph_ply = renderer.eval_graph_ply_at(mx, my, ui)
            if graph_ply is not None:
                core.go_to_ply(graph_ply)
                return
            cell = renderer.pixel_to_cell(mx, my)
            if cell is None:
                return
            col, row = cell
            if core.board.is_empty(col, row):
                core.try_play_move(col, row)
                return
            idx = core.find_applied_move_index(col, row)
            if idx is None:
                return
            ui.drag_move = StoneDrag(core.board.rev, idx, cell)
        elif ev.button == 3:
            cell = self.cell_at(ev.pos)
            if cell is not None:
                initial = core.session.analysis.candidate_selection.candidates.copy()
                ui.drag_candidates = CandidateDrag(core.board.rev, cell, initial)

    def handle_mouse_up(self, ev: pygame.event.Event) -> None:
        core, ui = self.core, self.ui
        if ev.button == 1:
            drag = ui.drag_move
            ui.drag_move = None
            if drag is not None and drag.board_rev == core.board.rev:
                cell = self.cell_at(ev.pos)
                if cell == drag.source:
                    core.try_swap_move()
                elif cell is not None:
                    core.try_drag_move(drag.index, drag.source, *cell)
        elif ev.button == 3:
            ui.drag_candidates = None

    def handle_events(self) -> bool:
        core, ui = self.core, self.ui
        drag_cells: set[Tuple[int, int]] = set()

        def collect_cell(pos: Tuple[int, int]) -> bool:
            drag = ui.drag_candidates
            if drag is None or drag.board_rev != core.board.rev:
                return False
            cell = self.cell_at(pos)
            if cell is None or cell == drag.last:
                return False
            if drag.last is None:
                drag_cells.add(drag.source)
            drag_cells.add(cell)
            drag.last = cell
            return True

        def apply_drag() -> None:
            if drag_cells:
                start = ui.drag_candidates.initial
                core.update_candidates(add=drag_cells - start, remove=drag_cells & start)
                drag_cells.clear()

        events = pygame.event.get()
        redraw = False
        polled_at = time.monotonic()
        for ev in events:
            if ev.type == pygame.MOUSEMOTION:
                if ev.buttons[2] and collect_cell(ev.pos):
                    redraw = True
                continue
            redraw = True
            if ev.type == pygame.MOUSEBUTTONUP and ev.button == 3:
                collect_cell(ev.pos)
            apply_drag()
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                self.held_key = ev if self.handle_keydown(ev) else None
                self.repeat_at = polled_at + KEY_REPEAT_DELAY
            elif ev.type == pygame.KEYUP and self.held_key is not None:
                if self.held_key.scancode == ev.scancode or self.held_key.mod != ev.mod:
                    self.held_key = None
            elif ev.type == pygame.WINDOWFOCUSLOST:
                self.held_key = None
                ui.cancel_drags()
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                self.handle_mouse_down(ev)
            elif ev.type == pygame.MOUSEBUTTONUP:
                self.handle_mouse_up(ev)
            elif ev.type == pygame.MOUSEWHEEL:
                if ev.y > 0:
                    core.step_back_n(ev.y)
                elif ev.y < 0:
                    core.step_forward_n(-ev.y)
            elif ev.type in (pygame.VIDEORESIZE, pygame.WINDOWRESIZED, pygame.WINDOWSIZECHANGED):
                size = pygame.display.get_window_size()
                if size != self.renderer.layout.window_size:
                    self.relayout()
        apply_drag()
        if self.running and self.held_key is not None and polled_at >= self.repeat_at:
            self.repeat_at += KEY_REPEAT_INTERVAL
            if self.repeat_at <= polled_at:
                self.repeat_at = polled_at + KEY_REPEAT_INTERVAL
            self.handle_keydown(self.held_key)
            redraw = True
        return redraw

    def draw_if_needed(self, report: AnalysisReport, redraw: bool) -> None:
        core, ui = self.core, self.ui
        pressed = pygame.key.get_pressed()
        show_prior = bool(pressed[pygame.K_t])
        show_coords = bool(pressed[pygame.K_c]) and not (
            pygame.key.get_mods() & (COMMAND_MODIFIERS | pygame.KMOD_SHIFT)
        )
        _update_engine_speed(core, ui, time.monotonic(), report)
        analysis = core.build_analysis_snapshot(report)
        hover = self.cell_at(pygame.mouse.get_pos())
        state = core.session.analysis
        graph_rows = state.cache.get(core.cache_key())
        frame = (hover, show_prior, show_coords, state.enabled, analysis, graph_rows, ui.speed_vps)
        if ui.show_engine_debug or core.is_batch_analysis_active():
            frame = None
        if redraw or frame is None or frame != self.previous_frame:
            self.renderer.draw_frame(ui, hover, show_prior, show_coords, analysis)
            pygame.display.flip()
            self.displayed_analysis = analysis
            self.displayed_position = self.analysis_position()
        self.previous_frame = frame

    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            deadline = time.monotonic() + 1 / FRAME_RATE
            redraw = self.handle_events()
            if not self.running:
                break
            report = self.core.tick(time.monotonic())
            self.core.advance_fast_batch_until(deadline)
            self.draw_if_needed(report, redraw)
            clock.tick(FRAME_RATE)


def run_gui(
    board: Board,
    engine: KataHexEngine,
    *,
    engine_profiles: tuple[EngineProfile, ...],
    current_engine_name: str,
    engine_echo: bool,
    analyze_interval_cs: int = DEFAULT_ANALYZE_INTERVAL_CS,
    ui_prefs: UiPrefs,
) -> None:
    os.environ.setdefault("SDL_VIDEO_ALLOW_HIGHDPI", "1")
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")

    core = GuiCore(board, engine, analyze_interval_cs=analyze_interval_cs)

    pygame.init()
    pygame.freetype.init()
    pygame.key.set_repeat()

    try:
        renderer = GuiRenderer(core, flags=pygame.RESIZABLE, board_orientation=ui_prefs.board_orientation)
        ui = UiState(ui_prefs, engine_profiles)
        for i, profile in enumerate(engine_profiles):
            if profile.game_type == board.game_type and profile.name == current_engine_name:
                ui.current_engine_idx = i
                break
        GuiController(core, renderer, ui, engine_echo).run()
    finally:
        pygame.quit()
        core.engine.close()

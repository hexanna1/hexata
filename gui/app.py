from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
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
from engine import KataHexEngine
from gui.analysis import AnalysisSnapshot
from gui.core import DEFAULT_ANALYZE_INTERVAL_CS, GuiCore
from gui.render import GuiRenderer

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
class UiState:
    prefs: UiPrefs
    engine_profiles: tuple[EngineProfile, ...] = ()
    current_engine_idx: int = 0
    drag_select: bool = False
    drag_added: bool = False
    drag_last_cell: Optional[Tuple[int, int]] = None
    drag_start_candidates: Optional[set[Tuple[int, int]]] = None
    drag_move: bool = False
    drag_move_from: Optional[Tuple[int, int]] = None
    drag_move_idx: Optional[int] = None
    show_help: bool = False
    show_engine_debug: bool = False
    speed_last_t: Optional[float] = None
    speed_last_total: Optional[int] = None
    speed_search_count: Optional[int] = None
    speed_key: Optional[Tuple[bytes, int]] = None
    speed_smoothed_vps: Optional[float] = None
    speed_shown_at: Optional[float] = None
    speed_vps: Optional[float] = None
    swap_click_candidate: bool = False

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
    # Full URLs are game-specific; paste should not switch game modes implicitly.
    hexworld_error = core.load_hexworld_text(text)
    if hexworld_error is None:
        on_success()
        return True
    hexata_error = core.load_hexata_format(text)
    if hexata_error is None:
        on_success()
        return True
    flexible_error = core.load_flexible_move_format(text)
    if flexible_error is None:
        on_success()
        return True
    logger.info("%s", hexworld_error)
    logger.info("%s", hexata_error)
    logger.info("%s", flexible_error)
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


def _update_engine_speed(core: GuiCore, ui: UiState, now: float) -> None:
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
    total, reported_at = core.engine.get_analysis_progress()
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

    if not core.replace_engine(new_engine):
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
    if not core.switch_game_type(new_engine):
        return False
    ui.current_engine_idx = profile_idx
    _reset_engine_speed(ui)
    return True


def next_configured_game_type(core: GuiCore, ui: UiState) -> Optional[GameType]:
    current_idx = GAME_TYPES.index(core.board.game_type)
    for offset in range(1, len(GAME_TYPES)):
        game_type = GAME_TYPES[(current_idx + offset) % len(GAME_TYPES)]
        if _default_engine_index(ui, game_type) is not None:
            return game_type
    return None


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

    flags = pygame.RESIZABLE
    renderer = GuiRenderer(
        core, flags=flags, board_orientation=ui_prefs.board_orientation
    )
    clock = pygame.time.Clock()

    scrap_ok = False
    try:
        pygame.scrap.init()
        pygame.scrap.set_mode(pygame.SCRAP_CLIPBOARD)
        scrap_ok = True
    except Exception:
        scrap_ok = False

    def _get_clipboard_fallback() -> Optional[str]:
        if sys.platform != "darwin":
            return None
        try:
            out = subprocess.run(["pbpaste"], check=False, capture_output=True, text=True)
        except Exception:
            return None
        text = out.stdout.strip()
        return text if text else None

    def get_clipboard_text() -> Optional[str]:
        if not scrap_ok:
            return _get_clipboard_fallback()
        try:
            raw = pygame.scrap.get(pygame.SCRAP_TEXT)
        except Exception:
            return _get_clipboard_fallback()
        if not raw:
            return _get_clipboard_fallback()
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="replace")
        else:
            text = str(raw)
        text = text.split("\x00", 1)[0]
        return text.strip()

    def set_clipboard_text(text: str) -> bool:
        if scrap_ok:
            try:
                pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
                return True
            except Exception:
                pass
        if sys.platform == "darwin":
            try:
                subprocess.run(
                    ["pbcopy"],
                    input=text,
                    check=False,
                    text=True,
                    capture_output=True,
                )
                return True
            except Exception:
                return False
        return False

    def save_screenshot() -> Optional[str]:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        shots_dir = os.path.join(base_dir, "screenshots")
        os.makedirs(shots_dir, exist_ok=True)
        # Filenames use second-level timestamps, so repeated saves in the same
        # second intentionally overwrite the previous screenshot.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = os.path.join(shots_dir, f"hexata-{stamp}.png")
        pygame.image.save(renderer.screen, path)
        return path

    def relayout_after_load() -> None:
        win_w, win_h = pygame.display.get_window_size()
        renderer.apply_window_size(win_w, win_h)

    def load_from_clipboard() -> None:
        text = get_clipboard_text()
        if not text:
            return
        load_position_text(text, core=core, on_success=relayout_after_load)

    def load_alternate_y_from_clipboard() -> None:
        text = get_clipboard_text()
        if not text:
            return
        load_alternate_y_move_text(text, core=core, on_success=relayout_after_load)

    def copy_hexworld_url() -> None:
        url = core.build_hexworld_url()
        set_clipboard_text(url)

    def copy_hexata_format() -> None:
        text = core.build_hexata_format()
        if text:
            set_clipboard_text(text)

    running = True
    held_key: Optional[pygame.event.Event] = None
    repeat_at = 0.0

    def current_hover_cell() -> Optional[Tuple[int, int]]:
        mx, my = renderer.window_to_surface_pos(pygame.mouse.get_pos())
        return renderer.pixel_to_cell(mx, my)

    def handle_keydown(ev: pygame.event.Event, ui: UiState) -> bool:
        """Run the shortcut and return whether it repeats while held."""
        nonlocal running
        awrn_steps = [0.00, 0.01, 0.02, 0.04, 0.10, 0.20, 0.50, 1.00, 2.00]
        mods = ev.mod
        ch = ev.unicode
        has_ctrl = bool(mods & COMMAND_MODIFIERS)
        has_shift = bool(mods & pygame.KMOD_SHIFT)
        is_redo_shortcut = has_ctrl and (
            ev.key == pygame.K_y or ((mods & pygame.KMOD_SHIFT) and ev.key == pygame.K_z)
        )
        is_undo_shortcut = has_ctrl and ev.key == pygame.K_z and not (mods & pygame.KMOD_SHIFT)

        def step_awrn(direction: int) -> None:
            current = core.session.analysis.wide_root_noise
            idx = min(range(len(awrn_steps)), key=lambda i: abs(awrn_steps[i] - current))
            if direction < 0:
                idx = max(0, idx - 1)
            elif direction > 0:
                idx = min(len(awrn_steps) - 1, idx + 1)
            core.set_analysis_wide_root_noise(awrn_steps[idx])

        if ch == "?":
            ui.show_help = not ui.show_help
        # `Ctrl+D` is reserved as an EOF-style quit shortcut; debug toggle stays on plain `d`.
        elif ev.key == pygame.K_d and not (ev.mod & pygame.KMOD_CTRL):
            ui.show_engine_debug = not ui.show_engine_debug
        elif ev.key == pygame.K_m:
            ui.prefs.show_move_numbers = not ui.prefs.show_move_numbers
        elif ev.key == pygame.K_ESCAPE or (
            ev.key == pygame.K_d and (ev.mod & pygame.KMOD_CTRL)
        ):
            running = False
        elif ev.key == pygame.K_SPACE:
            core.toggle_analysis()
        elif ev.key == pygame.K_b and (mods & pygame.KMOD_SHIFT) and has_ctrl:
            if not core.is_batch_analysis_active():
                core.start_batch_analysis(fast=False)
        elif ev.key == pygame.K_b and (mods & pygame.KMOD_SHIFT) and not has_ctrl:
            if not core.is_batch_analysis_active():
                core.start_batch_analysis(fast=True)
        elif ev.key == pygame.K_e and has_shift:
            cycle_engine_profile(
                core,
                ui,
                direction=-1 if has_ctrl else 1,
                engine_echo=engine_echo,
            )
        elif ev.key == pygame.K_e:
            ui.prefs.show_elo = not ui.prefs.show_elo
        elif ev.key == pygame.K_o and has_shift and not has_ctrl:
            ui.prefs.toggle_board_orientation()
            renderer.set_board_orientation(ui.prefs.board_orientation)
        elif ev.key == pygame.K_g and has_shift and not has_ctrl:
            next_type = next_configured_game_type(core, ui)
            if next_type is not None and switch_game_type(core, ui, next_type, engine_echo=engine_echo):
                renderer.apply_window_size(*pygame.display.get_window_size())
        elif ev.key == pygame.K_n and (mods & pygame.KMOD_SHIFT) and not has_ctrl:
            core.new_game()
        elif ev.key == pygame.K_v and has_ctrl and has_shift:
            load_alternate_y_from_clipboard()
        elif ev.key == pygame.K_v and has_ctrl:
            load_from_clipboard()
        elif ev.key == pygame.K_c and has_ctrl and (mods & pygame.KMOD_SHIFT):
            copy_hexata_format()
        elif ev.key == pygame.K_c and has_ctrl:
            copy_hexworld_url()
        elif ev.key == pygame.K_s and has_ctrl:
            save_screenshot()
        elif ev.key == pygame.K_c and (mods & pygame.KMOD_SHIFT):
            core.clear_analysis_caches()
        elif ev.key == pygame.K_p and (mods & pygame.KMOD_SHIFT) and not has_ctrl:
            core.try_pass_move()
            return True
        elif ev.key == pygame.K_s and not has_ctrl:
            core.try_swap_move()
        elif is_redo_shortcut:
            core.redo_edit()
            return True
        elif is_undo_shortcut:
            core.undo_edit()
            return True
        elif ev.key in (pygame.K_p, pygame.K_UP):
            core.step_back_n(10 if has_ctrl else 1)
            return True
        elif ev.key in (pygame.K_n, pygame.K_DOWN):
            core.step_forward_n(10 if has_ctrl else 1)
            return True
        elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT):
            direction = -1 if ev.key == pygame.K_LEFT else 1
            if has_shift:
                core.shift_branch(direction)
            else:
                core.go_sibling(direction)
            return True
        elif ev.key == pygame.K_f:
            core.go_first()
        elif ev.key == pygame.K_l:
            core.go_last()
        elif ev.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
            core.delete_tail()
            return True
        elif ev.key == pygame.K_x and (ev.mod & pygame.KMOD_SHIFT):
            core.clear_candidates()
        elif ch == ",":
            analysis = core.build_analysis_snapshot()
            pv = renderer.get_display_pv(current_hover_cell(), analysis)
            if renderer.should_show_pv(pv):
                core.try_play_moves(list(pv))
            else:
                top, _ = analysis.top_move
                if top is not None:
                    col, row = top
                    core.try_play_move(col, row)
            return True
        elif ch in ("+", "=", "-", "_"):
            core.adjust_pending_size(1 if ch in ("+", "=") else -1)
            return True
        elif ch in ("[", "]"):
            step_awrn(-1 if ch == "[" else 1)
            return True
        elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if core.apply_pending_size():
                renderer.apply_window_size(*pygame.display.get_window_size())
        return False

    def handle_mouse_down(ev: pygame.event.Event, ui: UiState) -> None:
        if ev.button == 1:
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
            ui.swap_click_candidate = False
            if cell is None:
                return
            col, row = cell
            if core.board.is_empty(col, row):
                core.try_play_move(col, row)
                return
            idx = core.find_applied_move_index(col, row)
            if idx is None:
                return
            if core.can_swap_move():
                history = core.applied_history()
                first_coords = core.move_coords(history[0]) if history else None
                ui.swap_click_candidate = first_coords == (col, row)
            ui.drag_move = True
            ui.drag_move_from = cell
            ui.drag_move_idx = idx
        elif ev.button == 3:
            mx, my = renderer.window_to_surface_pos(ev.pos)
            if renderer.pixel_to_cell(mx, my) is None:
                return
            ui.drag_select = True
            ui.drag_added = False
            ui.drag_last_cell = None
            ui.drag_start_candidates = set(core.session.analysis.candidate_selection.candidates)

    def handle_mouse_up(ev: pygame.event.Event, ui: UiState) -> None:
        if ev.button == 1:
            if ui.drag_move:
                mx, my = renderer.window_to_surface_pos(ev.pos)
                cell = renderer.pixel_to_cell(mx, my)
                if (
                    cell is not None
                    and ui.drag_move_from is not None
                    and cell != ui.drag_move_from
                    and ui.drag_move_idx is not None
                ):
                    col, row = cell
                    core.try_drag_move(ui.drag_move_idx, ui.drag_move_from, col, row)
                elif (
                    cell is not None
                    and ui.drag_move_from is not None
                    and cell == ui.drag_move_from
                    and ui.swap_click_candidate
                ):
                    core.try_swap_move()
            ui.drag_move = False
            ui.drag_move_from = None
            ui.drag_move_idx = None
            ui.swap_click_candidate = False
        elif ev.button == 3:
            if ui.drag_select:
                mx, my = renderer.window_to_surface_pos(ev.pos)
                cell = renderer.pixel_to_cell(mx, my)
                if cell is not None and not ui.drag_added:
                    col, row = cell
                    start = ui.drag_start_candidates or set()
                    if (col, row) in start:
                        core.remove_candidate(col, row)
                    else:
                        core.add_candidate(col, row)
            ui.drag_select = False
            ui.drag_added = False
            ui.drag_last_cell = None
            ui.drag_start_candidates = None

    def candidate_drag_cell(ev: pygame.event.Event, ui: UiState) -> Optional[Tuple[int, int]]:
        if not ui.drag_select or not ev.buttons[2]:
            return None
        mx, my = renderer.window_to_surface_pos(ev.pos)
        hover_cell = renderer.pixel_to_cell(mx, my)
        if hover_cell is None or hover_cell == ui.drag_last_cell:
            return None
        ui.drag_added = True
        ui.drag_last_cell = hover_cell
        return hover_cell

    def handle_events(ui: UiState) -> None:
        nonlocal running, held_key, repeat_at
        drag_cells: set[Tuple[int, int]] = set()

        def apply_drag() -> None:
            if drag_cells:
                start = ui.drag_start_candidates or set()
                core.update_candidates(add=drag_cells - start, remove=drag_cells & start)
                drag_cells.clear()

        events = pygame.event.get()
        polled_at = time.monotonic()
        for ev in events:
            if ev.type == pygame.MOUSEMOTION:
                cell = candidate_drag_cell(ev, ui)
                if cell is not None:
                    drag_cells.add(cell)
                continue
            # Process candidate changes before an event can read or modify the position.
            apply_drag()
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                held_key = ev if handle_keydown(ev, ui) else None
                repeat_at = polled_at + KEY_REPEAT_DELAY
            elif ev.type == pygame.KEYUP and held_key is not None:
                if held_key.scancode == ev.scancode or held_key.mod != ev.mod:
                    held_key = None
            elif ev.type == pygame.WINDOWFOCUSLOST:
                held_key = None
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                handle_mouse_down(ev, ui)
            elif ev.type == pygame.MOUSEBUTTONUP:
                handle_mouse_up(ev, ui)
            elif ev.type == pygame.MOUSEWHEEL:
                if ev.y > 0:
                    core.step_back_n(ev.y)
                elif ev.y < 0:
                    core.step_forward_n(-ev.y)
            elif ev.type == pygame.VIDEORESIZE:
                renderer.apply_window_size(ev.w, ev.h)
        apply_drag()
        if running and held_key is not None and polled_at >= repeat_at:
            repeat_at += KEY_REPEAT_INTERVAL
            if repeat_at <= polled_at:
                repeat_at = polled_at + KEY_REPEAT_INTERVAL
            handle_keydown(held_key, ui)

    def update_frame_state(now: float, ui: UiState) -> Tuple[bool, bool, AnalysisSnapshot]:
        pressed = pygame.key.get_pressed()
        show_prior = bool(pressed[pygame.K_t])
        mods = pygame.key.get_mods()
        show_coords = bool(pressed[pygame.K_c]) and not (
            mods & (pygame.KMOD_CTRL | pygame.KMOD_META | pygame.KMOD_GUI | pygame.KMOD_SHIFT)
        )
        analysis = core.build_analysis_snapshot()

        _update_engine_speed(core, ui, now)

        return show_prior, show_coords, analysis

    current_engine_idx = 0
    for i, profile in enumerate(engine_profiles):
        if profile.game_type == board.game_type and profile.name == current_engine_name:
            current_engine_idx = i
            break

    ui = UiState(
        prefs=ui_prefs,
        engine_profiles=engine_profiles,
        current_engine_idx=current_engine_idx,
    )
    try:
        while running:
            frame_started_at = time.monotonic()
            handle_events(ui)
            if not running:
                break
            core.tick(time.monotonic())
            # Finish advancing before drawing so clicks match the displayed position.
            core.advance_fast_batch_until(frame_started_at + 1 / FRAME_RATE)
            now = time.monotonic()
            show_prior, show_coords, analysis = update_frame_state(now, ui)
            hover_cell = current_hover_cell()
            renderer.draw_frame(ui, hover_cell, show_prior, show_coords, analysis)
            pygame.display.flip()
            clock.tick(FRAME_RATE)
    finally:
        pygame.quit()
        core.engine.close()

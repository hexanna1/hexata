from __future__ import annotations

from collections import deque
from contextlib import suppress
import re
import sys
import threading
import subprocess
import math
import time
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import count
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from board import Board, GameType, MoveKind, Side, coord_to_human, human_letters_to_col

# -------------------- coords --------------------
# Three coordinate systems:
# 1) Board coords (GUI): "a1" is top-left. col increases right, row increases down.
#    (col,row) are 1-indexed. Examples: a1 -> (1,1), b1 -> (2,1), a2 -> (1,2).
# 2) Hex engine "play" coords: send `play <B|W> (x,y)` with x=2*col+row-2, y=2*row-1.
#    Examples: a1 -> (1,1), b1 -> (3,1), a2 -> (2,3).
#    Y engine coords are direct board coords, so the adapter sends human coords like "a1".
# 3) Hex engine "kata-analyze" tokens (Go-style like "G4"):
#    Letters are Go-style columns skipping I (A=1..H=8,J=9,...) -> value p.
#    Number is 2 * (row counted from bottom of board), so row_from_bottom = num//2.
#    Decode with board size N: row = (N + 1) - row_from_bottom;
#    col = (p - row + 1)//2 (must be integer for a legal cell).
def board_to_engine_xy(col: int, row: int) -> Tuple[int, int]:
    # x = 2*col + row - 2, y = 2*row - 1
    return (2 * col + row - 2, 2 * row - 1)


def with_config_overrides(cmd: list[str], overrides: str) -> list[str]:
    end = next((i for i, arg in enumerate(cmd) if arg in {"--", "-ignore_rest"}), len(cmd))
    return [*cmd[:end], "-override-config", overrides, *cmd[end:]]


def engine_side(side: Side) -> str:
    return "B" if side == Side.RED else "W"


def board_to_engine_vertex(col: Optional[int], row: Optional[int], game_type: GameType = GameType.HEX) -> str:
    if col is None or row is None:
        return "pass"
    match game_type:
        case GameType.HEX:
            x, y = board_to_engine_xy(col, row)
            return f"({x},{y})"
        case GameType.Y:
            return coord_to_human(col, row)
    raise AssertionError(f"Unhandled game type: {game_type}")


EngineMove = Tuple[Side, Optional[int], Optional[int]]


def engine_swap_transform_active(board: Board) -> bool:
    return board.game_type.swap_transposes and board.swap_active


def map_side_to_engine(side: Side, swap_transform: bool) -> Side:
    return side.other() if swap_transform else side


def map_coords_to_engine(col: int, row: int, swap_transform: bool) -> Tuple[int, int]:
    return (row, col) if swap_transform else (col, row)


def engine_position_moves(board: Board) -> tuple[EngineMove, ...]:
    swap = engine_swap_transform_active(board)
    moves = []
    for move in board.history:
        if move.kind == MoveKind.SWAP:
            continue
        side = map_side_to_engine(move.side, swap)
        if move.kind == MoveKind.PASS:
            moves.append((side, None, None))
        else:
            col, row = map_coords_to_engine(move.col, move.row, swap)
            moves.append((side, col, row))
    return tuple(moves)


# -------------------- analysis token -> board (col,row) --------------------
_MOVE_TOKEN_RE = re.compile(r"^\s*([A-Za-z]+)\s*([0-9]+)\s*$")
_GTP_ALPH = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # skip I (Go-style)


def gtp_letters_to_int_skipI(s: str) -> int:
    v = 0
    for ch in s.upper():
        i = _GTP_ALPH.find(ch)
        if i < 0:
            return 0
        v = v * 25 + (i + 1)
    return v


def int_to_gtp_letters_skipI(v: int) -> Optional[str]:
    if v <= 0:
        return None
    out: List[str] = []
    while v:
        v, rem = divmod(v - 1, 25)
        out.append(_GTP_ALPH[rem])
    return "".join(reversed(out))


def _parse_y_analysis_move_token(tok: str, board_n: int) -> Optional[Tuple[int, int]]:
    m = _MOVE_TOKEN_RE.match(tok.strip())
    if not m:
        return None
    col = human_letters_to_col(m.group(1))
    row = int(m.group(2))
    if not GameType.Y.in_bounds(board_n, col, row):
        return None
    return (col, row)


def parse_analysis_move_token(
    tok: str,
    board_n: int,
    game_type: GameType | str = GameType.HEX,
) -> Optional[Tuple[int, int]]:
    t = tok.strip()
    if t.lower() in ("pass", "resign"):
        return None
    game_type = GameType.parse(game_type)
    match game_type:
        case GameType.Y:
            return _parse_y_analysis_move_token(t, board_n)
        case GameType.HEX:
            m = _MOVE_TOKEN_RE.match(t)
            if not m:
                return None

            p = gtp_letters_to_int_skipI(m.group(1))
            num = int(m.group(2))
            if p <= 0 or num <= 0 or num % 2:
                return None

            row_from_bottom = num // 2
            row = (board_n + 1) - row_from_bottom
            tmp = p - row + 1
            if tmp % 2:
                return None
            col = tmp // 2
            return (col, row) if game_type.in_bounds(board_n, col, row) else None
    raise AssertionError(f"Unhandled game type: {game_type}")


def to_analysis_token(
    col: int,
    row: int,
    board_n: int,
    game_type: GameType | str = GameType.HEX,
) -> Optional[str]:
    game_type = GameType.parse(game_type)
    if not game_type.in_bounds(board_n, col, row):
        return None
    match game_type:
        case GameType.Y:
            return coord_to_human(col, row)
        case GameType.HEX:
            letters = int_to_gtp_letters_skipI(2 * col + row - 1)
            if letters is None:
                return None
            row_from_bottom = (board_n + 1) - row
            return f"{letters}{2 * row_from_bottom}"
    raise AssertionError(f"Unhandled game type: {game_type}")


# -------------------- parse kata-analyze output (minimal fields) --------------------
_INFO_REC_RE = re.compile(
    r"\binfo\s+move\s+(\S+)\s+(.*?)(?=\binfo\s+move\s+\S+\s+|$)", re.DOTALL
)
_FIELD_RE: Dict[str, re.Pattern] = {}


def _get_field(txt: str, name: str, cast):
    if name not in _FIELD_RE:
        _FIELD_RE[name] = re.compile(rf"\b{name}\s+([^\s]+)")
    m = _FIELD_RE[name].search(txt)
    if not m:
        return None
    try:
        return cast(m.group(1))
    except Exception:
        return None


@dataclass(frozen=True, slots=True)
class AnalysisMove:
    move: str
    order: Optional[int]
    col: Optional[int]
    row: Optional[int]
    winrate: Optional[float]
    visits: Optional[int]
    prior: Optional[float]
    pv: Optional[Tuple[Tuple[int, int], ...]]
    is_symmetry_of: Optional[str] = None


def analysis_total_visits(recs: Iterable[AnalysisMove]) -> int:
    return sum(r.visits or 0 for r in recs if r.is_symmetry_of is None)


@dataclass(frozen=True)
class AnalysisReport:
    rows: tuple[AnalysisMove, ...] = ()
    reported_at: Optional[float] = None
    failed: bool = False

    @cached_property
    def visits(self) -> int:
        return analysis_total_visits(self.rows)

    @cached_property
    def transposed_rows(self) -> tuple[AnalysisMove, ...]:
        def transpose(r: AnalysisMove) -> AnalysisMove:
            move = r.move
            if r.col is not None and r.row is not None:
                move = coord_to_human(r.row, r.col)
            pv = tuple((y, x) for x, y in r.pv) if r.pv is not None else None
            return replace(r, move=move, col=r.row, row=r.col, pv=pv)

        return tuple(transpose(r) for r in self.rows)


EMPTY_REPORT = AnalysisReport()


@dataclass(frozen=True, slots=True)
class RawNNResult:
    white_win: Optional[float]
    policy_rows: Tuple[Tuple[Optional[float], ...], ...]
    policy_pass: Optional[float]


class RawNNError(RuntimeError):
    pass


def parse_kata_analyze_line(
    line: str,
    board_n: int,
    game_type: GameType | str = GameType.HEX,
) -> List[AnalysisMove]:
    if "info move " not in line:
        return []

    out: List[AnalysisMove] = []
    for m in _INFO_REC_RE.finditer(line):
        move, rest = m.group(1), m.group(2)
        pv_pos = rest.find(" pv ")
        pv: Optional[Tuple[Tuple[int, int], ...]] = None
        if pv_pos >= 0:
            pv_str = rest[pv_pos + 4 :].strip()
            rest = rest[:pv_pos]
            if pv_str:
                pv_list: List[Tuple[int, int]] = []
                for tok in pv_str.split():
                    coord = parse_analysis_move_token(
                        tok, board_n=board_n, game_type=game_type
                    )
                    if coord is None:
                        break
                    pv_list.append(coord)
                if pv_list:
                    pv = tuple(pv_list)

        visits = _get_field(rest, "visits", int)
        if visits == 0:
            continue
        winrate = _get_field(rest, "winrate", float)
        prior = _get_field(rest, "prior", float)
        order = _get_field(rest, "order", int)

        coord = parse_analysis_move_token(move, board_n=board_n, game_type=game_type)
        col: Optional[int] = None
        row: Optional[int] = None
        if coord is not None:
            col, row = coord

        out.append(
            AnalysisMove(
                move=move,
                order=order,
                col=col,
                row=row,
                winrate=winrate,
                visits=visits,
                prior=prior,
                pv=pv,
                is_symmetry_of=_get_field(rest, "isSymmetryOf", str),
            )
        )

    def sort_order(r: AnalysisMove) -> int:
        return r.order if r.order is not None else 10**9

    out.sort(key=sort_order)
    by_move = {r.move: r for r in out}
    if len(by_move) != len(out):
        return sorted(by_move.values(), key=sort_order)
    return out


def _parse_float_maybe_nan(tok: str) -> Optional[float]:
    if tok == "NAN":
        return None
    v = float(tok)
    return None if math.isnan(v) else v


def parse_kata_raw_nn_block(text: str) -> RawNNResult:
    white_win: Optional[float] = None
    policy_pass: Optional[float] = None
    rows: List[Tuple[Optional[float], ...]] = []
    in_policy = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("="):
            continue
        if line.startswith("whiteWin "):
            white_win = float(line.split()[1])
            continue
        if line == "policy":
            in_policy = True
            continue
        if not in_policy:
            continue
        if line.startswith("policyPass"):
            policy_pass = _parse_float_maybe_nan(line.split()[-1])
            break
        rows.append(tuple(_parse_float_maybe_nan(tok) for tok in line.split()))
    return RawNNResult(white_win=white_win, policy_rows=tuple(rows), policy_pass=policy_pass)


# -------------------- engine plumbing --------------------
def _pump(stream, cb: Optional[Callable[[str], None]] = None) -> None:
    for line in iter(stream.readline, ""):
        if cb:
            cb(line)


def send_line(p: subprocess.Popen, s: str, hook: Optional[Callable[[str], None]] = None) -> bool:
    if p.stdin is None:
        return False
    try:
        p.stdin.write(s + "\n")
        p.stdin.flush()
        if hook:
            hook(s)
    except BrokenPipeError:
        with suppress(BrokenPipeError):
            p.stdin.close()
        return False
    except Exception:
        return False
    return True


@dataclass(slots=True)
class _RawNNCapture:
    request_id: int
    lines: List[str]
    done: bool = False
    error: Optional[str] = None


class KataHexEngine:
    def __init__(
        self,
        board_size: int,
        *,
        cmd: List[str],
        game_type: GameType = GameType.HEX,
        engine_echo: bool = False,
        suppress_stderr: bool = True,
    ):
        self.board_n = board_size
        self.game_type = game_type
        self._report = EMPTY_REPORT
        self._lock = threading.Lock()
        self._awaiting_ack = False
        self._analysis_id: Optional[int] = None
        self._size_rejected = False
        self._request_ids = count(1)
        self._param_cache: Dict[str, Union[str, float, int]] = {}
        self._io_lock = threading.Lock()
        self._io_log: List[Tuple[str, str, int]] = []
        self._io_max = 200
        self._stderr_lines: deque[str] = deque(maxlen=8)
        self._engine_echo = engine_echo
        self._suppress_stderr = suppress_stderr
        self._reply_lock = threading.Lock()
        self._raw_nn_capture: Optional[_RawNNCapture] = None
        self._raw_nn_ready = threading.Event()
        self._stdout_closed = threading.Event()

        def on_line(line: str):
            with self._lock:
                analysis_id = self._analysis_id
                if analysis_id is None:
                    return
                if self._awaiting_ack:
                    tag = line.strip().partition(" ")[0]
                    if tag == f"?{analysis_id}" or (tag == f"={analysis_id}" and self._size_rejected):
                        self._fail_analysis()
                    elif tag == f"={analysis_id}":
                        self._awaiting_ack = False
                    return
                board_n = self.board_n
            recs = parse_kata_analyze_line(line, board_n=board_n, game_type=self.game_type)
            if recs:
                report = AnalysisReport(tuple(recs), time.monotonic())
                with self._lock:
                    if self._analysis_id == analysis_id:
                        self._report = report

        sized_at_launch = False
        if cmd[1:2] == ["gtp"]:
            overrides = "reportAnalysisWinratesAs=SIDETOMOVE"
            if {"-config", "-model"}.issubset(cmd) and {"--", "-ignore_rest"}.isdisjoint(cmd):
                sized_at_launch = True
                overrides += f",defaultBoardXSize={board_size},defaultBoardYSize={board_size},ponderingEnabled=false"
            cmd = with_config_overrides(cmd, overrides)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def on_stdout_line(line: str) -> None:
            self._echo_debug(line)
            self._log_io("in", line)
            # ID 0 is reserved for boardsize. A rejection leaves the engine on its old board.
            if line.startswith(("=0", "?0")):
                self._size_rejected = line.startswith("?")
                return
            if self._capture_raw_nn_line(line):
                return
            on_line(line)

        def pump_stdout() -> None:
            try:
                _pump(self.proc.stdout, on_stdout_line)
            finally:
                with self._lock:
                    self._stdout_closed.set()
                    if self._analysis_id is not None:
                        self._fail_analysis()
                self._raw_nn_ready.set()

        threading.Thread(target=pump_stdout, daemon=True).start()
        if self.proc.stderr is not None:
            threading.Thread(target=_pump, args=(self.proc.stderr, self._on_stderr_line), daemon=True).start()

        # The wire command also sizes launchers that ignore config overrides.
        self.set_board_size(board_size)
        if not sized_at_launch:
            self.clear_board()
        self._check_startup_health()

    def set_board_size(self, n: int) -> None:
        self.clear_analysis()
        self.board_n = n
        self._send(f"0 boardsize {n}")

    def clear_board(self) -> None:
        self.clear_analysis()
        self._send("clear_board")

    def clear_analysis(self) -> None:
        with self._lock:
            self._analysis_id = None
            self._report = EMPTY_REPORT

    def clear_cache(self) -> None:
        self.clear_analysis()
        self._send("clear_cache")

    def stop_analysis(self) -> None:
        with self._lock:
            self._analysis_id = None
        self.cancel_reply_capture()
        self._send("stop")

    def play(self, side: Side, col: Optional[int], row: Optional[int]) -> None:
        self._send(f"play {engine_side(side)} {board_to_engine_vertex(col, row, self.game_type)}")

    def undo(self) -> None:
        self._send("undo")

    def kata_set_param(self, name: str, value: Union[str, float, int]) -> None:
        cached = self._param_cache.get(name)
        if cached == value:
            return
        self._param_cache[name] = value
        self._send(f"kata-set-param {name} {value}")

    def start_analysis(
        self,
        side_to_analyze: Side,
        interval_cs: int,
        allow_filters: Sequence[Tuple[Side, Sequence[Tuple[int, int]]]] = (),
    ) -> None:
        parts = ["kata-analyze", engine_side(side_to_analyze), str(interval_cs)]
        for side, moves in allow_filters:
            tokens: List[str] = []
            for col, row in moves:
                tok = to_analysis_token(col, row, self.board_n, self.game_type)
                if tok is None:
                    raise ValueError(f"Invalid analysis move: {(col, row)!r}")
                tokens.append(tok)
            if tokens:
                parts.extend(["allow", engine_side(side), ",".join(tokens), "1"])
        # Arm the reader before sending: the engine may acknowledge immediately.
        with self._lock:
            self._analysis_id = analysis_id = next(self._request_ids)
            self._awaiting_ack = True
            self._report = EMPTY_REPORT
        if not self._send(f"{analysis_id} " + " ".join(parts)):
            with self._lock:
                if self._analysis_id == analysis_id:
                    self._fail_analysis()

    def _fail_analysis(self) -> None:
        self._analysis_id = None
        self._report = AnalysisReport(failed=True)

    def get_analysis(self) -> AnalysisReport:
        with self._lock:
            return self._report

    def start_kata_raw_nn(self, symmetry: int = 0) -> bool:
        # KataHex implicitly stops live analysis when running kata-raw-nn, so callers
        # do not need to send an explicit stop first; reset our local analysis state
        # and switch to the raw-NN reply capture path here.
        self.clear_analysis()
        with self._reply_lock:
            cap = self._raw_nn_capture
            if cap is not None and not cap.done:
                return False
            cap = _RawNNCapture(request_id=next(self._request_ids), lines=[])
            self._raw_nn_capture = cap
            self._raw_nn_ready.clear()
        if not self._send(f"{cap.request_id} kata-raw-nn {symmetry}"):
            with self._reply_lock:
                cap.error = "Could not send raw NN request"
                cap.done = True
                self._raw_nn_ready.set()
        return True

    def wait_for_raw_nn(self, timeout: float) -> bool:
        return self._raw_nn_ready.wait(timeout)

    def poll_kata_raw_nn(self) -> Tuple[bool, Optional[RawNNResult]]:
        with self._reply_lock:
            cap = self._raw_nn_capture
            if cap is None:
                return (True, None)
            if not cap.done and not self._stdout_closed.is_set():
                return (False, None)
            self._raw_nn_capture = None
        if cap.error is not None:
            raise RawNNError(cap.error)
        if not cap.done:
            raise RawNNError("Engine output closed during raw NN request")
        if not cap.lines:
            return (True, None)
        try:
            return (True, parse_kata_raw_nn_block("".join(cap.lines)))
        except (ValueError, IndexError):
            return (True, None)

    def cancel_reply_capture(self) -> None:
        with self._reply_lock:
            self._raw_nn_capture = None

    def _capture_raw_nn_line(self, line: str) -> bool:
        with self._reply_lock:
            cap = self._raw_nn_capture
            if cap is None or cap.done:
                return False
            if not cap.lines:
                # Earlier commands may still have replies in stdout.
                tag, _, body = line.strip().partition(" ")
                if tag == f"?{cap.request_id}":
                    cap.error = body or "Engine rejected raw NN request"
                    cap.done = True
                elif tag == f"={cap.request_id}":
                    if self._size_rejected:
                        cap.done = True
                    else:
                        cap.lines.append(line)
            else:
                cap.lines.append(line)
                cap.done = line.startswith("policyPass") or not line.strip()
            if cap.done:
                self._raw_nn_ready.set()
            return True

    def _send(self, s: str) -> bool:
        return not self._stdout_closed.is_set() and send_line(self.proc, s, self._log_out)

    @staticmethod
    def _truncate_io(msg: str, n: int = 20) -> str:
        cleaned = msg.replace("\n", " ").strip()
        return cleaned[:n]

    def _echo_debug(self, msg: str) -> None:
        if not self._engine_echo:
            return
        sys.stderr.write(msg)
        sys.stderr.flush()

    def _on_stderr_line(self, line: str) -> None:
        if not self._suppress_stderr:
            self._echo_debug(line)
        stripped = line.strip()
        if stripped:
            self._stderr_lines.append(stripped)

    def _check_startup_health(self) -> None:
        time.sleep(0.2)
        code = self.proc.poll()
        if code is not None:
            detail = self._stderr_lines[-1] if self._stderr_lines else f"exit code {code}"
            raise RuntimeError(f"Engine exited during startup: {detail}")

    def _log_io(self, direction: str, msg: str) -> None:
        short = self._truncate_io(msg)
        with self._io_lock:
            if self._io_log and self._io_log[-1][0] == direction and self._io_log[-1][1] == short:
                d, s, c = self._io_log[-1]
                self._io_log[-1] = (d, s, c + 1)
            else:
                self._io_log.append((direction, short, 1))
            if len(self._io_log) > self._io_max:
                self._io_log = self._io_log[-self._io_max :]

    def _log_out(self, msg: str) -> None:
        self._log_io("out", msg)

    def get_io_log(self, max_items: int = 40) -> List[Tuple[str, str, int]]:
        with self._io_lock:
            if max_items <= 0:
                return []
            return list(self._io_log[-max_items:])

    def close(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import zip_longest
from typing import NoReturn, Optional, Sequence, Tuple

from board import (
    MAX_BOARD_SIZE,
    MIN_BOARD_SIZE,
    Board,
    GameType,
    Move,
    MoveKind,
    Side,
)
from engine import KataHexEngine
from formats import flexible_moves, hexata, hexworld
from gui.analysis import GuiCoreAnalysisMixin
from gui.lifecycle import EngineLifecycle
from gui.state import EditRecord, SessionState
from history_tree import HistoryNode, MoveTree, TreeEdit

DEFAULT_ANALYZE_INTERVAL_CS = 15


@dataclass(slots=True)
class MovelistCell:
    node: HistoryNode
    # Character-cell column in the monospace movelist font.
    column: int
    label: str
    side: Side
    played: bool = False


@dataclass(slots=True)
class MovelistRow:
    ply: int
    cells: tuple[MovelistCell, ...]


@dataclass(slots=True)
class MovelistView:
    rows: tuple[MovelistRow, ...]
    widths: dict[int, int]
    by_node: dict[HistoryNode, MovelistCell]
    path: list[MovelistCell]

    def focus(self, tree: MoveTree) -> None:
        for cell in self.path:
            cell.played = False
        self.path = [self.by_node[node] for node in tree.path_to(tree.cursor)]
        for cell in self.path:
            cell.played = True

    @property
    def focus_row(self) -> int:
        return max(0, len(self.path) - 1)


@dataclass(slots=True)
class EvalGraphData:
    moves: tuple[Move, ...]
    prefix_keys: tuple[bytes, ...]


class GuiCore(GuiCoreAnalysisMixin):
    def __init__(
        self,
        board: Board,
        engine: KataHexEngine,
        *,
        analyze_interval_cs: int = DEFAULT_ANALYZE_INTERVAL_CS,
    ) -> None:
        self.board = board
        self._key_rev = None
        self.engine = engine
        self.analyze_interval_cs = analyze_interval_cs
        if engine.game_type != board.game_type:
            raise ValueError("Engine game type does not match board game type")

        self.session = SessionState(pending_size=board.n)
        self.lifecycle = EngineLifecycle(self)

    # -------------------- tree accessors --------------------
    # The move tree is the canonical logical history. `board.history` is only the
    # currently applied/materialized path, which differs after swap because move 1
    # is transposed on the board.
    def applied_history(self) -> Sequence[Move]:
        return self.board.history

    def current_path_moves(self) -> list[Move]:
        return self.session.tree.current_path_moves()

    def mainline_tail_moves(self) -> list[Move]:
        return self.session.tree.mainline_tail_moves()

    def visible_line_moves(self) -> list[Move]:
        return self.session.tree.visible_line_moves()

    def current_ply(self) -> int:
        return len(self.board.history)

    def next_mainline_move(self) -> Optional[Move]:
        return self.session.tree.next_mainline_move()

    def next_variation_moves(self) -> list[Move]:
        return self.session.tree.variation_moves()

    # -------------------- edit history --------------------
    def _board_at(
        self, tree: MoveTree, cursor: Optional[HistoryNode] = None, *, size: Optional[int] = None
    ) -> Board:
        board = Board(self.board.n if size is None else size, self.engine.game_type)
        for node in tree.path_to(tree.cursor if cursor is None else cursor):
            if not board.apply_move(node.move):
                raise AssertionError(f"Illegal move while materializing tree: {node.move}")
        return board

    def _restore_position(self, board: Board, candidates: frozenset[Tuple[int, int]]) -> None:
        if any(not board.is_empty(*candidate) for candidate in candidates):
            raise AssertionError("Candidate is not empty in target position")
        if (
            board.n != self.board.n
            or board.game_type != self.board.game_type
            or board.history != self.board.history
        ):
            self.board.replace_position(board)
        selection = self.session.analysis.candidate_selection
        selection.candidates.clear()
        selection.candidates.update(candidates)
        selection.root_key = None

    def _move_cursor(self, target: HistoryNode) -> None:
        tree = self.session.tree
        if target is tree.cursor.parent:
            if not self.board.undo():
                raise AssertionError("Cannot undo current move")
        elif target.parent is tree.cursor:
            if not self.board.apply_move(target.move):
                raise AssertionError(f"Illegal child move: {target.move}")
        else:
            self.board.replace_position(self._board_at(tree, target))
        tree.cursor = target

    def _commit_edit(self, edit: TreeEdit, board: Optional[Board] = None) -> bool:
        with self.lifecycle.position_change():
            candidates = self.session.analysis.candidate_selection.candidates
            self.session.edit_undo.append((edit, frozenset(candidates)))
            self.session.edit_redo.clear()
            if board is not None:
                self.board.replace_position(board)
        return True

    def _reset_session(
        self,
        tree: MoveTree,
        *,
        size: Optional[int] = None,
        engine: Optional[KataHexEngine] = None,
    ) -> None:
        with self.lifecycle.position_change():
            if engine is not None:
                self.engine = engine
            board = self._board_at(tree, size=size)
            self._restore_position(board, frozenset())
            self.session.tree = tree
            if size is not None:
                self.session.pending_size = size
            self.clear_all_cached_analysis()
            self.session.edit_undo.clear()
            self.session.edit_redo.clear()

    def _reverse_edit(self, source: list[EditRecord], target: list[EditRecord]) -> bool:
        if not source:
            return False
        with self.lifecycle.position_change():
            edit, candidates = source.pop()
            target.append((edit, frozenset(self.session.analysis.candidate_selection.candidates)))
            edit.reverse()
            tree = self.session.tree
            self._restore_position(self._board_at(tree), candidates)
        return True

    def undo_edit(self) -> bool:
        return self._reverse_edit(self.session.edit_undo, self.session.edit_redo)

    def redo_edit(self) -> bool:
        return self._reverse_edit(self.session.edit_redo, self.session.edit_undo)

    # -------------------- board and engine sync --------------------
    def _assert_never(self, value: MoveKind) -> NoReturn:
        raise AssertionError(f"Unhandled move kind: {value}")

    @staticmethod
    def _apply_legal_prefix(board: Board, moves: Sequence[Move]) -> int:
        for i, mv in enumerate(moves):
            if not board.apply_move(mv):
                return i
        return len(moves)

    def move_coords(self, mv: Move) -> Optional[Tuple[int, int]]:
        match mv.kind:
            case MoveKind.PLACE:
                return (mv.col, mv.row)
            case MoveKind.PASS:
                return None
            case MoveKind.SWAP:
                return None
        return self._assert_never(mv.kind)

    def replace_engine(self, new_engine: KataHexEngine) -> bool:
        return self.lifecycle.replace_engine(new_engine)

    def switch_game_type(self, new_engine: KataHexEngine) -> bool:
        if new_engine is self.engine:
            return False
        game_type = new_engine.game_type
        if game_type == self.board.game_type:
            new_engine.close()
            return False
        if not MIN_BOARD_SIZE <= new_engine.board_n <= MAX_BOARD_SIZE:
            new_engine.close()
            return False
        self._reset_session(MoveTree(), size=new_engine.board_n, engine=new_engine)
        return True

    def find_applied_move_index(self, col: int, row: int) -> Optional[int]:
        for idx, mv in enumerate(self.applied_history()):
            coords = self.move_coords(mv)
            if coords == (col, row):
                return idx
        return None

    # -------------------- import and export --------------------
    def _import_size_error(self, size: int, *, source: str) -> Optional[str]:
        if MIN_BOARD_SIZE <= size <= MAX_BOARD_SIZE:
            return None
        return f"{source} size {size} out of range ({MIN_BOARD_SIZE}-{MAX_BOARD_SIZE})."

    @staticmethod
    def _parse_hexata_size_prefix(text: str) -> Optional[int]:
        i = 0
        while i < len(text) and text[i].isdigit():
            i += 1
        if i == 0 or i >= len(text) or text[i] != ",":
            return None
        try:
            return int(text[:i])
        except ValueError:
            return None

    def _url_game_type_error(self, text: str) -> Optional[str]:
        url_game_type = hexworld.url_game_type(text)
        if url_game_type is None or url_game_type == self.board.game_type:
            return None
        return (
            f"Position is for {url_game_type.value}; "
            f"current game is {self.board.game_type.value}"
        )

    def load_hexworld_text(self, text: str) -> Optional[str]:
        if game_type_error := self._url_game_type_error(text):
            return game_type_error

        try:
            size, past_moves, future_moves_parsed, _next_side = hexworld.parse_hexworld_position(
                text,
                game_type=self.board.game_type,
            )
        except Exception as exc:
            return f"HexWorld parse failed: {exc}"

        size_error = self._import_size_error(size, source="HexWorld")
        if size_error is not None:
            return size_error

        all_moves = past_moves + future_moves_parsed
        probe = Board(size, self.board.game_type)
        applied = self._apply_legal_prefix(probe, all_moves)
        if applied < len(all_moves):
            mv = all_moves[applied]
            if mv.kind == MoveKind.PLACE:
                return f"HexWorld illegal/duplicate move: {mv.label}"
            if mv.kind == MoveKind.SWAP:
                return "HexWorld illegal swap token placement"
            return "HexWorld illegal move"

        self._reset_session(MoveTree(past_moves, future_moves_parsed), size=size)
        return None

    def is_swapped_stone_index(self, idx: int) -> bool:
        return idx == 0 and self.swap_active()

    def build_hexworld_url(self) -> str:
        return hexworld.build_position_url(
            self.board.game_type,
            self.board.n,
            self.current_path_moves(),
            self.mainline_tail_moves(),
        )

    def build_hexata_format(self) -> str:
        return hexata.build_hexata_format(self.board.n, self.session.tree)

    def load_hexata_format(self, text: str) -> Optional[str]:
        if game_type_error := self._url_game_type_error(text):
            return game_type_error
        if hexworld.url_game_type(text) is not None:
            text = hexworld.extract_hash(text)

        prefixed_size = self._parse_hexata_size_prefix(text)
        if prefixed_size is not None:
            prefixed_error = self._import_size_error(prefixed_size, source="Hexata format")
            if prefixed_error is not None:
                return prefixed_error
        try:
            size, tree = hexata.parse_hexata_format(text, game_type=self.board.game_type)
        except ValueError as exc:
            return f"Hexata format parse failed: {exc}"

        size_error = self._import_size_error(size, source="Hexata format")
        if size_error is not None:
            return size_error

        self._reset_session(tree, size=size)
        return None

    def load_flexible_move_format(self, text: str) -> Optional[str]:
        try:
            moves = flexible_moves.parse_flexible_move_format(
                text, board_size=self.board.n, game_type=self.board.game_type
            )
        except ValueError as exc:
            return f"Flexible move format parse failed: {exc}"

        self._reset_session(MoveTree(moves), size=self.board.n)
        return None

    def load_alternate_y_move_format(self, text: str) -> Optional[str]:
        if self.board.game_type != GameType.Y:
            return "Alternate Y move format requires Y"
        try:
            moves = flexible_moves.parse_alternate_y_move_format(
                text, board_size=self.board.n
            )
        except ValueError as exc:
            return f"Alternate Y move format parse failed: {exc}"

        self._reset_session(MoveTree(moves), size=self.board.n)
        return None

    # -------------------- move navigation and editing --------------------
    def go_to_node(self, node: HistoryNode) -> bool:
        if node is self.session.tree.cursor:
            return False
        with self.lifecycle.position_change():
            self._move_cursor(node)
        return True

    def new_game(self) -> None:
        self._reset_session(MoveTree())

    def step_back(self) -> bool:
        return self.step_back_n(1)

    def step_forward(self) -> bool:
        return self.step_forward_n(1)

    def go_sibling(self, direction: int) -> bool:
        target = self.session.tree.sibling_cursor(direction)
        return target is not None and self.go_to_node(target)

    def shift_branch(self, direction: int) -> bool:
        edit = TreeEdit(self.session.tree)
        if not edit.shift_current_branch(direction):
            return False
        return self._commit_edit(edit)

    def _step(self, count: int, *, forward: bool) -> bool:
        node = self.session.tree.cursor
        for _ in range(count):
            next_node = node.preferred_child if forward else node.parent
            if next_node is None:
                break
            node = next_node
        return self.go_to_node(node)

    def step_back_n(self, count: int) -> bool:
        return self._step(count, forward=False)

    def step_forward_n(self, count: int) -> bool:
        return self._step(count, forward=True)

    def go_first(self) -> bool:
        return self.go_to_node(self.session.tree.root)

    def go_last(self) -> bool:
        return self.go_to_node(self.session.tree.cursor.mainline_end())

    def go_to_ply(self, ply: int) -> bool:
        delta = ply - self.current_ply()
        return self._step(abs(delta), forward=delta > 0)

    def delete_tail(self) -> bool:
        tree = self.session.tree
        node = tree.cursor.preferred_child or tree.cursor
        if node is tree.root:
            return False
        edit = TreeEdit(tree)
        board = None
        if node is tree.cursor:
            board = self.board.copy()
            if not board.undo():
                raise AssertionError("Cannot delete current move")
            tree.cursor = node.parent
        edit.remove(node)
        return self._commit_edit(edit, board)

    def _play_line(self, moves: Sequence[Move]) -> bool:
        board = self.board.copy()
        applied = self._apply_legal_prefix(board, moves)
        if not applied:
            return False
        edit = TreeEdit(self.session.tree)
        edit.play_line(moves[:applied])
        return self._commit_edit(edit, board)

    def try_play_moves(self, moves: Sequence[Tuple[int, int]]) -> bool:
        if not moves or not self.board.is_empty(*moves[0]):
            return False
        side = self.current_side()
        line = []
        for col, row in moves:
            line.append(Move.place(side, col, row))
            side = side.other()
        return self._play_line(line)

    def try_play_move(self, col: int, row: int) -> bool:
        return self.try_play_moves([(col, row)])

    def can_swap_move(self) -> bool:
        moves = self.applied_history()
        return len(moves) == 1 and moves[0].kind == MoveKind.PLACE and moves[0].side == Side.RED

    def try_pass_move(self) -> bool:
        return self._play_line([Move.pass_(self.current_side())])

    def try_swap_move(self) -> bool:
        if not self.can_swap_move():
            return False
        first = self.applied_history()[0]
        return self._play_line([Move.swap(self.current_side(), first.col, first.row)])

    def _prune_invalid_descendants(self, edit: TreeEdit, node: HistoryNode, board: Board) -> None:
        stack: list[tuple[HistoryNode, Board]] = [(node, board)]
        while stack:
            parent, parent_board = stack.pop()
            children = list(parent.children)
            for i, child in enumerate(children, 1):
                probe = parent_board if i == len(children) else parent_board.copy()
                if not probe.apply_move(child.move):
                    edit.remove(child)
                    continue
                stack.append((child, probe))

    def try_drag_move(self, idx: int, src: Tuple[int, int], col: int, row: int) -> bool:
        tree = self.session.tree
        path_nodes = tree.path_to(tree.cursor)
        if idx < 0 or idx >= len(path_nodes):
            return False
        mv = self.applied_history()[idx]
        if self.move_coords(mv) != src:
            return False
        # Only drag onto currently empty cells; future tail conflicts can be
        # pruned after the edited prefix is rebuilt, but applied stones stay fixed.
        if not self.board.is_empty(col, row):
            return False

        edit_node = path_nodes[idx]
        if edit_node.move.kind != MoveKind.PLACE:
            return False

        target_col, target_row = (row, col) if idx == 0 and self.swap_transpose_active() else (col, row)
        new_move = Move.place(side=edit_node.move.side, col=target_col, row=target_row)
        probe = self._board_at(tree, edit_node.parent)
        if not probe.apply_move(new_move):
            return False

        edit = TreeEdit(tree)
        existing = edit_node.parent.find_child(new_move)
        edit.replace_move(edit_node, new_move)
        if idx == 0:
            for child in edit_node.children:
                if child.move.kind == MoveKind.SWAP:
                    edit.replace_move(child, Move.swap(child.move.side, target_col, target_row))
        if existing is not None:
            edit_node = edit.merge_equivalent_siblings(edit_node, existing)
        self._prune_invalid_descendants(edit, edit_node, probe)
        return self._commit_edit(edit, self._board_at(tree))

    def apply_pending_size(self) -> bool:
        if self.session.pending_size == self.board.n:
            return False
        self._reset_session(MoveTree(), size=self.session.pending_size)
        return True

    def adjust_pending_size(self, delta: int) -> None:
        self.session.pending_size = max(
            MIN_BOARD_SIZE,
            min(MAX_BOARD_SIZE, self.session.pending_size + delta),
        )

    # -------------------- view models --------------------
    def build_eval_graph_data(self) -> EvalGraphData:
        past_moves = list(self.applied_history())
        future_moves = self.mainline_tail_moves()
        moves = past_moves + future_moves
        states = self._cache_key_states()
        keys = [self._append_cache_key(states, mv) for mv in past_moves]
        if future_moves:
            probe = self.board.copy()
            for mv in future_moves:
                if not probe.apply_move(mv):
                    raise AssertionError(f"Illegal eval-graph future move: {mv}")
                if mv.kind == MoveKind.SWAP:
                    # Swap rewrites the opening in applied board history. Keep
                    # earlier graph points, then continue from the new history.
                    states = self._cache_key_states()
                    for applied in probe.history[:-1]:
                        self._append_cache_key(states, applied)
                keys.append(self._append_cache_key(states, probe.history[-1]))
        return EvalGraphData(moves=tuple(moves), prefix_keys=tuple(keys))

    def _movelist_lane_offsets(self) -> dict[HistoryNode, int]:
        # Pack siblings using only the left and right edges at each depth.
        contours: dict[HistoryNode, deque[tuple[int, int]]] = {}
        offsets: dict[HistoryNode, int] = {}
        stack: list[tuple[HistoryNode, bool]] = [(self.session.tree.root, False)]
        while stack:
            current, expanded = stack.pop()
            if not expanded:
                stack.append((current, True))
                for child in reversed(current.children):
                    stack.append((child, False))
                continue
            packed = contours.pop(current.children[0]) if current.children else deque()
            for child in current.variation_children():
                incoming = contours.pop(child)
                shift = max(right - left for (_, right), (left, _) in zip(packed, incoming))
                offsets[child] = shift
                merged: deque[tuple[int, int]] = deque()
                for existing, added in zip_longest(packed, incoming):
                    if added is None:
                        merged.append(existing)
                    elif existing is None:
                        merged.append((added[0] + shift, added[1] + shift))
                    else:
                        merged.append((existing[0], added[1] + shift))
                packed = merged
            packed.appendleft((0, 1))
            contours[current] = packed
        return offsets

    def build_movelist_view(self) -> MovelistView:
        tree = self.session.tree
        offsets = self._movelist_lane_offsets()
        by_node: dict[HistoryNode, MovelistCell] = {}
        row_cells: list[list[MovelistCell]] = []
        lane_widths: dict[int, int] = {}
        stack = [(child, 0, offsets.get(child, 0)) for child in reversed(tree.root.children)]
        while stack:
            node, row, lane = stack.pop()
            label = node.move.label
            cell = MovelistCell(node, lane, label, node.move.side)
            by_node[node] = cell
            if row == len(row_cells):
                row_cells.append([])
            row_cells[row].append(cell)
            lane_widths[lane] = max(lane_widths.get(lane, 0), len(label))
            for child in reversed(node.children):
                stack.append((child, row + 1, lane + offsets.get(child, 0)))

        lane_starts = {}
        x = 0
        for lane in range(max(lane_widths, default=-1) + 1):
            lane_starts[lane] = x
            x += lane_widths.get(lane, 0) + 1
        for cell in by_node.values():
            cell.column = lane_starts[cell.column]
        widths = {lane_starts[lane]: width for lane, width in lane_widths.items()}
        rows = tuple(MovelistRow(i, tuple(cells)) for i, cells in enumerate(row_cells, 1))
        view = MovelistView(rows, widths, by_node, [])
        view.focus(tree)
        return view

from __future__ import annotations

from dataclasses import dataclass, field

from board import Board, GameType, Move, MoveKind, human_letters_to_col
from formats.hexworld import IGNORED_HEXWORLD_TOKENS, move_to_token, parse_hexworld_prefix
from history_tree import HistoryNode, MoveTree


def _mainline_tail_node(tree: MoveTree) -> HistoryNode:
    node = tree.root
    while node.preferred_child is not None:
        node = node.preferred_child
    return node


def build_hexata_format(size: int, tree: MoveTree) -> str:
    parts = [f"{size},"]
    cursor = None if tree.cursor is _mainline_tail_node(tree) else tree.cursor
    if cursor is tree.root:
        parts.append(",")
    stack: list[HistoryNode | str] = []
    if tree.root.preferred_child is not None:
        stack.append(tree.root.preferred_child)
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            parts.append(node)
            continue
        parts.append(move_to_token(node.move))
        if node is cursor:
            parts.append(",")
        if node.preferred_child is not None:
            stack.append(node.preferred_child)
        if node is node.parent.preferred_child:
            for peer in reversed(node.parent.variation_children()):
                stack.extend((")", peer, "("))
    return "".join(parts)


@dataclass(slots=True)
class _Parser:
    text: str
    game_type: GameType = GameType.HEX
    pos: int = field(init=False, default=0)
    tree: MoveTree = field(init=False, default_factory=MoveTree)
    size: int = field(init=False, default=0)
    cursor_node: HistoryNode | None = field(init=False, default=None)

    def parse(self) -> tuple[int, MoveTree]:
        if not self.text:
            raise ValueError("Move text is empty")
        if any(ch.isspace() for ch in self.text):
            raise ValueError("Whitespace is not allowed in move text")
        prefix_end = self.text.find(",")
        if prefix_end < 0:
            raise ValueError("Move text must include a board prefix")
        cols, rows, _configs = parse_hexworld_prefix(self.text[:prefix_end])
        if cols != rows:
            raise ValueError(f"Non-square boards are not supported: {cols}x{rows}")
        self.size = cols
        self.pos = prefix_end + 1
        self._consume_ignored_tokens()
        if self._take(","):
            self._mark_cursor(self.tree.root)
        if self.pos < len(self.text):
            self._parse_moves()
        if self.pos != len(self.text):
            raise ValueError(f"Unexpected trailing text at position {self.pos + 1}")
        self.tree.cursor = self.cursor_node or _mainline_tail_node(self.tree)
        return self.size, self.tree

    def _peek(self) -> str | None:
        if self.pos >= len(self.text):
            return None
        return self.text[self.pos]

    def _take(self, token: str) -> bool:
        if not self.text.startswith(token, self.pos):
            return False
        self.pos += len(token)
        self._consume_ignored_tokens()
        return True

    def _mark_cursor(self, node: HistoryNode) -> None:
        if self.cursor_node is not None:
            raise ValueError("Only one cursor marker is allowed")
        self.cursor_node = node

    def _consume_ignored_tokens(self) -> None:
        while True:
            for token in IGNORED_HEXWORLD_TOKENS:
                if self.text.startswith(token, self.pos):
                    self.pos += len(token)
                    break
            else:
                return

    def _parse_move_token(self, board: Board) -> Move:
        side = board.to_play
        if self.text.startswith(":p", self.pos):
            self.pos += 2
            return Move.pass_(side=side)
        if self.text.startswith(":s", self.pos):
            self.pos += 2
            first = board.history[0] if board.history else None
            if first is None or first.kind != MoveKind.PLACE:
                raise ValueError("Swap token can only appear after an opening move")
            return Move.swap(side=side, col=first.col, row=first.row)

        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos].isalpha():
            if not self.text[self.pos].islower():
                raise ValueError(f"Move coordinates must be lowercase at position {self.pos + 1}")
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Expected move token at position {start + 1}")
        letters = self.text[start:self.pos]
        digits_start = self.pos
        while self.pos < len(self.text) and self.text[self.pos].isdigit():
            self.pos += 1
        if self.pos == digits_start:
            raise ValueError(f"Expected row number at position {digits_start + 1}")
        row = int(self.text[digits_start:self.pos])
        return Move.place(side=side, col=human_letters_to_col(letters), row=row)

    def _parse_moves(self) -> None:
        board = Board(self.size, self.game_type)
        node = self.tree.root
        suspended: list[HistoryNode] = []
        while True:
            if self._peek() in (None, ")"):
                raise ValueError("Empty variation is not allowed")
            if self._peek() == ",":
                raise ValueError(f"Invalid cursor marker at position {self.pos + 1}")
            mv = self._parse_move_token(board)
            if self.tree.find_child(node, mv) is not None:
                raise ValueError(f"Duplicate sibling move in tree text: {move_to_token(mv)}")
            if not board.apply_move(mv):
                raise ValueError(f"Illegal move in tree text: {move_to_token(mv)}")
            node = self.tree.append_child(node, mv)
            self._consume_ignored_tokens()
            if self._take(","):
                self._mark_cursor(node)

            while suspended and self._take(")"):
                resume = suspended.pop()
                while node is not resume.parent:
                    board.undo()
                    node = node.parent
                board.apply_move(resume.move)
                node = resume

            if self._take("("):
                suspended.append(node)
                board.undo()
                node = node.parent
            elif self._peek() in (None, ")"):
                if suspended:
                    raise ValueError(f"Expected ')' at position {self.pos + 1}")
                return


def parse_hexata_format(
    text: str, *, game_type: GameType | str = GameType.HEX
) -> tuple[int, MoveTree]:
    return _Parser(text=text, game_type=GameType.parse(game_type)).parse()

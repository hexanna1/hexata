from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

from board import Move


@dataclass(slots=True, eq=False)
class HistoryNode:
    move: Optional[Move]
    parent: Optional["HistoryNode"] = None
    children: list["HistoryNode"] = field(default_factory=list)

    @property
    def preferred_child(self) -> Optional["HistoryNode"]:
        return self.children[0] if self.children else None

    def mainline_end(self) -> HistoryNode:
        node = self
        while node.children:
            node = node.children[0]
        return node

    def variation_children(self) -> list["HistoryNode"]:
        return self.children[1:]

    def find_child(self, move: Move) -> Optional[HistoryNode]:
        for child in self.children:
            if child.move == move:
                return child
        return None


class MoveTree:
    def __init__(self, past_moves: Sequence[Move] = (), future_moves: Sequence[Move] = ()) -> None:
        self.rev = 0
        self.root = HistoryNode(move=None)
        self.cursor = self.append_line(self.root, past_moves)
        self.append_line(self.cursor, future_moves)

    def path_to(self, node: HistoryNode) -> list[HistoryNode]:
        out: list[HistoryNode] = []
        while node.parent is not None:
            out.append(node)
            node = node.parent
        if node is not self.root:
            raise AssertionError("Cursor does not belong to target tree")
        out.reverse()
        return out

    def current_path_moves(self) -> list[Move]:
        return [node.move for node in self.path_to(self.cursor)]

    def mainline_tail_moves(self) -> list[Move]:
        out: list[Move] = []
        node = self.cursor.preferred_child
        while node is not None:
            out.append(node.move)
            node = node.preferred_child
        return out

    def visible_line_moves(self) -> list[Move]:
        return self.current_path_moves() + self.mainline_tail_moves()

    def next_mainline_move(self) -> Optional[Move]:
        child = self.cursor.preferred_child
        return None if child is None else child.move

    def variation_moves(self) -> list[Move]:
        return [child.move for child in self.cursor.variation_children()]

    def sibling_cursor(self, direction: int) -> Optional[HistoryNode]:
        if direction not in (-1, 1):
            raise AssertionError(f"Invalid sibling direction: {direction}")
        # Prefer the same ply. Left can also return to a shorter preferred line.
        fallback = None
        for depth, node in enumerate(reversed(self.path_to(self.cursor))):
            siblings = node.parent.children
            if len(siblings) == 1:
                continue
            idx = siblings.index(node)
            if direction == 1:
                neighbors = reversed(siblings[idx + 1 :])
            else:
                neighbors = siblings[:idx]
                if neighbors and fallback is None:
                    fallback = neighbors[-1]
            stack = [(neighbor, depth) for neighbor in neighbors]
            while stack:
                branch, remaining = stack.pop()
                if remaining == 0:
                    return branch
                children = reversed(branch.children) if direction == 1 else branch.children
                for child in children:
                    stack.append((child, remaining - 1))
        return fallback.mainline_end() if fallback is not None else None

    def append_child(self, parent: HistoryNode, move: Move) -> HistoryNode:
        child = HistoryNode(move=move, parent=parent)
        parent.children.append(child)
        self.rev += 1
        return child

    def append_line(self, node: HistoryNode, moves: Sequence[Move]) -> HistoryNode:
        for move in moves:
            node = self.append_child(node, move)
        return node


class TreeEdit:
    """Reversible changes to an existing tree, including its cursor."""

    def __init__(self, tree: MoveTree) -> None:
        self.tree = tree
        self._cursor = tree.cursor
        self._saved: dict[HistoryNode, tuple[Optional[Move], list[HistoryNode]]] = {}

    def _save(self, node: HistoryNode) -> None:
        if node not in self._saved:
            self._saved[node] = node.move, node.children.copy()

    def reverse(self) -> None:
        tree = self.tree
        tree.cursor, self._cursor = self._cursor, tree.cursor
        if self._saved:
            tree.rev += 1
        for node, (move, children) in self._saved.items():
            for child in node.children:
                child.parent = None
            self._saved[node] = node.move, node.children
            node.move, node.children = move, children
        # A merge can transfer a child between two saved parents.
        for node in self._saved:
            for child in node.children:
                child.parent = node

    def play_line(self, moves: Sequence[Move]) -> None:
        tree = self.tree
        for i, move in enumerate(moves):
            child = tree.cursor.find_child(move)
            if child is None:
                self._save(tree.cursor)
                tree.cursor = tree.append_line(tree.cursor, moves[i:])
                return
            tree.cursor = child

    def replace_move(self, node: HistoryNode, move: Move) -> None:
        self._save(node)
        node.move = move
        self.tree.rev += 1

    def remove(self, node: HistoryNode) -> None:
        parent = node.parent
        self._save(parent)
        parent.children.remove(node)
        node.parent = None
        self.tree.rev += 1

    def shift_current_branch(self, direction: int) -> bool:
        if direction not in (-1, 1):
            raise AssertionError(f"Invalid branch shift direction: {direction}")
        node = self.tree.cursor
        while node.parent is not None:
            siblings = node.parent.children
            if len(siblings) > 1:
                idx = siblings.index(node)
                target_idx = idx + direction
                if not 0 <= target_idx < len(siblings):
                    return False
                self._save(node.parent)
                siblings[idx], siblings[target_idx] = siblings[target_idx], siblings[idx]
                self.tree.rev += 1
                return True
            node = node.parent
        return False

    def merge_equivalent_siblings(self, first: HistoryNode, second: HistoryNode) -> HistoryNode:
        if first is second:
            return first
        parent = first.parent
        if parent is None or second.parent is not parent or first.move != second.move:
            raise AssertionError("Can only merge siblings with identical moves")
        if parent.children.index(second) < parent.children.index(first):
            first, second = second, first

        self.remove(second)
        stack = [(first, second)]
        while stack:
            preferred, absorbed = stack.pop()
            if self.tree.cursor is absorbed:
                self.tree.cursor = preferred
            for child in list(absorbed.children):
                match = preferred.find_child(child.move)
                if match is None:
                    self.remove(child)
                    self._save(preferred)
                    child.parent = preferred
                    preferred.children.append(child)
                else:
                    stack.append((match, child))
        return first

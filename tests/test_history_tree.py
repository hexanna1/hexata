import unittest
import sys

from board import Move, Side
from history_tree import MoveTree, TreeEdit


class MoveTreeTests(unittest.TestCase):
    @staticmethod
    def _pass_line(depth: int, start_side: Side = Side.RED) -> list[Move]:
        moves = []
        side = start_side
        for _ in range(depth):
            moves.append(Move.pass_(side=side))
            side = Side.BLUE if side == Side.RED else Side.RED
        return moves

    def test_deep_operations_handle_large_trees(self):
        old_limit = sys.getrecursionlimit()
        depth = 50
        recursion_limit = depth - 5
        sys.setrecursionlimit(recursion_limit)
        try:
            merge_tree = MoveTree()
            root = merge_tree.root
            first = merge_tree.append_child(root, Move.place(side=Side.RED, col=1, row=1))
            second = merge_tree.append_child(root, Move.place(side=Side.RED, col=1, row=1))
            node_a, node_b = first, second
            for mv in self._pass_line(depth, start_side=Side.BLUE):
                node_a = merge_tree.append_child(node_a, mv)
                node_b = merge_tree.append_child(node_b, mv)

            merge_tree.cursor = node_b
            before = merge_tree.path_to(node_b)
            edit = TreeEdit(merge_tree)
            merged = edit.merge_equivalent_siblings(first, second)

            self.assertIs(merged, root.children[0])
            self.assertEqual(len(root.children), 1)
            self.assertIs(merge_tree.cursor, node_a)
            edit.reverse()
            self.assertEqual(root.children, [first, second])
            self.assertEqual(merge_tree.path_to(merge_tree.cursor), before)
            edit.reverse()
            self.assertIs(merge_tree.cursor, node_a)
            self.assertIsNone(merge_tree.sibling_cursor(1))
        finally:
            sys.setrecursionlimit(old_limit)


if __name__ == "__main__":
    unittest.main()

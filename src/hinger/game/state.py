#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: Group D01 (four-person team)
@date:   04/12/2026

"""


class State:
    """A position of the Hinger game on a 5x5 board.

    grid is a 2D list holding the number of counters in each cell
    (0 means the cell is empty).
    """

    def __init__(self, grid):
        """Store a copy of the grid so the caller's list is not changed."""
        self.grid = [row[:] for row in grid]

    def __str__(self):
        """Rows of numbers separated by spaces, like Figure 1.1."""
        lines = []
        for row in self.grid:
            lines.append(" ".join(str(n) for n in row))
        return "\n".join(lines)

    # utility methods
    def copy(self):
        """Return a new State with its own copy of the grid."""
        return State(self.grid)

    def letter_to_cell(self, letter):
        """Turn a move letter ('A' to 'Y') into (row, col).
        Returns None if the letter is not a valid board position."""
        if not isinstance(letter, str) or len(letter) != 1:
            return None
        index = ord(letter) - ord('A')
        if index < 0 or index > 24:
            return None
        return index // 5, index % 5

    def cell_to_letter(self, r, c):
        """Turn (row, col) into its move letter."""
        return chr(ord('A') + r * 5 + c)

    def is_active(self, r, c):
        """True if (r, c) is on the board and has at least one counter."""
        if r < 0 or r > 4 or c < 0 or c > 4:
            return False
        return self.grid[r][c] > 0

    def is_empty(self):
        """True if there are no counters left on the board."""
        for row in self.grid:
            for n in row:
                if n > 0:
                    return False
        return True

    def active_cells(self):
        """List of (row, col) for every active cell."""
        cells = []
        for r in range(5):
            for c in range(5):
                if self.grid[r][c] > 0:
                    cells.append((r, c))
        return cells

    def neighbours(self, r, c):
        """Active cells next to (r, c), including diagonals."""
        result = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                if self.is_active(r + dr, c + dc):
                    result.append((r + dr, c + dc))
        return result

    def move_cost(self, r, c):
        """Cost of a move at (r, c) = number of active neighbours."""
        return len(self.neighbours(r, c))

    def is_hinger(self, r, c):
        """A hinger has exactly one counter and removing it increases
        the number of regions. Try the removal, count, then put it back."""
        if not self.is_active(r, c) or self.grid[r][c] != 1:
            return False
        before = self.numRegions()
        self.grid[r][c] = 0
        after = self.numRegions()
        self.grid[r][c] = 1
        return after > before

    # methods required by the brief
    def move(self, letter):
        """Remove one counter from the cell given by letter.
        Returns True if the move was legal and has been made,
        or False (and changes nothing) if it is not legal."""
        cell = self.letter_to_cell(letter)
        if cell is None:
            return False
        r, c = cell
        if not self.is_active(r, c):
            return False
        self.grid[r][c] -= 1
        return True

    def successors(self):
        """Generator: yield the new State obtained by removing one
        counter from each active cell."""
        for r, c in self.active_cells():
            new_state = self.copy()
            new_state.grid[r][c] -= 1
            yield new_state

    def numRegions(self):
        """Count the active regions using a flood fill (depth first search).
        Cells are connected if they touch horizontally, vertically
        or diagonally."""
        visited = set()
        regions = 0
        for cell in self.active_cells():
            if cell in visited:
                continue
            # new region found: visit every cell connected to it
            regions += 1
            stack = [cell]
            visited.add(cell)
            while stack:
                r, c = stack.pop()
                for n in self.neighbours(r, c):
                    if n not in visited:
                        visited.add(n)
                        stack.append(n)
        return regions

    def numHingers(self):
        """Number of hinger cells in the current state."""
        count = 0
        for r, c in self.active_cells():
            if self.is_hinger(r, c):
                count += 1
        return count


def tester():
    """Tests for the State class."""
    # State s1 from Figure 1.1
    sa = State([[1, 1, 0, 0, 1],
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 0, 0, 1]])
    print("State s1:")
    print(sa)
    print("Regions:", sa.numRegions(), "(expected 2)")
    assert sa.numRegions() == 2
    assert len(sa.active_cells()) == 11

    # s1 -> s2 with move Y: cost 2, no bonus
    print("\nMove Y cost:", sa.move_cost(4, 4), "(expected 2)")
    assert sa.move_cost(4, 4) == 2
    assert not sa.is_hinger(4, 4)
    s2 = sa.copy()
    assert s2.move('Y')
    print("State s2:")
    print(s2)
    assert sa.grid[4][4] == 1  # the original did not change
    assert s2.is_hinger(2, 2)
    print("Hingers in s2:", s2.numHingers())

    # s2 -> s3 with move M: cost 3, hinger so bonus 100
    print("\nMove M cost:", s2.move_cost(2, 2), "(expected 3)")
    assert s2.move_cost(2, 2) == 3
    s3 = s2.copy()
    assert s3.move('M')
    print("State s3:")
    print(s3)
    print("Regions:", s3.numRegions(), "(expected 3)")
    assert s3.numRegions() == 3

    # illegal moves must be refused and change nothing
    before = str(sa)
    for bad in ['C', 'Z', 'z', '5', 'AA', '']:
        assert not sa.move(bad)
    assert str(sa) == before
    print("\nIllegal moves refused: ok")

    # successors: one new state per active cell, parent unchanged
    children = list(sa.successors())
    assert len(children) == 11
    assert str(sa) == before
    for child in children:
        assert child.grid is not sa.grid
    print("Successors:", len(children), "(expected 11)")

    # a row of three: only the middle one is a hinger
    row = State([[1, 1, 1, 0, 0]] + [[0] * 5 for i in range(4)])
    assert row.numHingers() == 1 and row.is_hinger(0, 1)

    # a cell with two counters is not a hinger
    two = State([[2, 1, 0, 0, 0]] + [[0] * 5 for i in range(4)])
    assert not two.is_hinger(0, 0)

    # empty board
    empty = State([[0] * 5 for i in range(5)])
    assert empty.is_empty()
    assert empty.numRegions() == 0
    assert empty.numHingers() == 0
    assert list(empty.successors()) == []

    print("\nAll tests passed.")


if __name__ == "__main__":
    tester()

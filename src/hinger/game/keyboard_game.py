"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes the play function for Task 3

@author: Group D01 (four-person team)
@date:   04/12/2026

"""

import builtins
import random

from hinger.game.state import State
from hinger.game.agent import Agent


def get_move(agent, state, mode="alphabeta"):
    """Asking player fot the move (an agent uses the given mode)"""
    if agent is None:
        return input("Your move (A-Y, or Z to end the game): ").strip().upper()
    return agent.next_move(state, mode)


def show_board(state):
    """Print the letters you can play.
    An empty cell is shown as '.', because it cannot be played."""
    for r in range(5):
        letters = []
        for c in range(5):
            if state.is_active(r, c):
                letters.append(state.cell_to_letter(r, c))
            else:
                letters.append(".")
        print(" ".join(letters))


def play(state, agentA, agentB, mode="alphabeta"):
    """Whole game will be played and results will be returned
    mode is optional: the strategy our agents use ('minimax' or 'alphabeta'),
    so play(state, agentA, agentB) still works as the spec asks."""
    board = state.copy()          
    players = [agentA, agentB]
    names = []
    for i in range(2):
        if players[i] is None:
            names.append("Human " + "AB"[i])
        else:
            names.append(players[i].name)
    if names[0] == names[1]:  # same name: add a letter to tell them apart
        names = [names[0] + " (A)", names[1] + " (B)"]
    scores = [100, 100]
    turn = 0  # 0 = player A, 1 = player B

    show_board(board)
    while not board.is_empty():
        other = 1 - turn
        letter = get_move(players[turn], board, mode)

        # 'Z' means the player gives up, so they lose
        if letter == 'Z':
            print(names[turn], "played Z and loses")
            return names[other], scores[other]

        # an illegal move (empty cell, not on the board, None...) loses
        cell = None
        if isinstance(letter, str):
            cell = board.letter_to_cell(letter)
        if cell is None or not board.is_active(cell[0], cell[1]):
            print(names[turn], "made an illegal move:", letter)
            return names[other], scores[other]

        # work out cost and bonus before the counter is removed
        r, c = cell
        cost = board.move_cost(r, c)
        bonus = 0
        if board.is_hinger(r, c):
            bonus = 100
        board.move(letter)
        scores[turn] = scores[turn] - cost + bonus

        print(names[turn], "plays", letter, "(cost", cost, "bonus", bonus, ")")
        show_board(board)
        print("Scores:", names[0], scores[0], "-", names[1], scores[1], "\n")
        turn = other

    # all counters removed: the higher score wins
    if scores[0] == scores[1]:
        print("Draw")
        return None
    if scores[0] > scores[1]:
        winner = 0
    else:
        winner = 1
    print(names[winner], "wins with", scores[winner])
    return names[winner], scores[winner]


class FakeAgent:
    """Simple player used for testing: plays a fixed list of moves."""

    def __init__(self, name, moves):
        """A scripted player for the tests: plays the given moves in order."""
        self.name = name
        self.moves = list(moves)

    def next_move(self, state, mode=None):
        """Returns the next scripted move, or None when there are none left."""
        self.last_mode = mode  # remembered so the tests can check it
        if len(self.moves) == 0:
            return None
        return self.moves.pop(0)


def make_state(cells):
    """5x5 State with one counter on each (row, col) in cells."""
    grid = [[0] * 5 for i in range(5)]
    for r, c in cells:
        grid[r][c] = 1
    return State(grid)


def random_board():
    """A random 5x5 board: each cell gets a counter with a 50% chance."""
    grid = []
    for r in range(5):
        row = []
        for c in range(5):
            row.append(random.randint(0, 1))
        grid.append(row)
    return State(grid)


def tester():
    """Tests for play()."""
    # draw: two cells that are not neighbours, both players pay nothing
    s = make_state([(0, 0), (4, 4)])
    assert play(s, FakeAgent("P", "A"), FakeAgent("Q", "Y")) is None

    # win on score: A pays cost 1, B pays 0
    s = make_state([(0, 0), (0, 1)])
    assert play(s, FakeAgent("P", "A"), FakeAgent("Q", "B")) == ("Q", 100)

    # hinger bonus: M is a hinger in s2, so P gets +100 - 3
    s2 = State([[1, 1, 0, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]])
    result = play(s2, FakeAgent("P", "MABFGE"), FakeAgent("Q", "DNOSTH"))
    assert result[0] == "P" and result[1] > 150

    # the starting state is not changed by play()
    s = make_state([(0, 0), (0, 1)])
    before = str(s)
    play(s, FakeAgent("P", "A"), FakeAgent("Q", "B"))
    assert str(s) == before

    # illegal move on an empty cell: opponent wins
    s = make_state([(0, 0), (4, 4)])
    assert play(s, FakeAgent("P", "E"), FakeAgent("Q", "Y")) == ("Q", 100)

    # illegal moves that are not on the board
    for bad in ["5", "AA", "a", ""]:
        s = make_state([(0, 0), (4, 4)])
        assert play(s, FakeAgent("P", "A"), FakeAgent("Q", bad)) == ("P", 100)

    # playing Z loses
    s = make_state([(0, 0), (4, 4)])
    assert play(s, FakeAgent("P", "Z"), FakeAgent("Q", "Y")) == ("Q", 100)

    # an agent that returns None while there are counters loses
    s = make_state([(0, 0), (4, 4)])
    assert play(s, FakeAgent("P", ""), FakeAgent("Q", "Y")) == ("Q", 100)

    # empty board: nobody can move, so it is a draw
    assert play(make_state([]), FakeAgent("P", "A"), FakeAgent("Q", "B")) is None

    # human player: pretend the keyboard input is 'a' and then 'z'
    answers = ["a", "z"]
    real_input = builtins.input
    builtins.input = lambda prompt="": answers.pop(0)
    s = make_state([(0, 0), (4, 4), (2, 2)])
    result = play(s, None, FakeAgent("Q", "YC"))
    builtins.input = real_input
    assert result == ("Q", 100)  # human typed z, so the agent wins

    # the mode is passed on to the agent (alphabeta when no mode is given)
    p = FakeAgent("P", "A")
    play(make_state([(0, 0), (4, 4)]), p, FakeAgent("Q", "Y"), "minimax")
    assert p.last_mode == "minimax"
    p = FakeAgent("P", "A")
    play(make_state([(0, 0), (4, 4)]), p, FakeAgent("Q", "Y"))
    assert p.last_mode == "alphabeta"

    print("\nAll tests passed.")


def choose_mode():
    """Ask which mode our agent should play in."""
    while True:
        answer = input("Agent mode: 1 = minimax, 2 = alphabeta (Enter = alphabeta): ").strip().lower()
        if answer in ("1", "minimax"):
            return "minimax"
        if answer in ("", "2", "alphabeta"):
            return "alphabeta"
        print("Please type 1 or 2.")


# Run "python -m hinger.game.keyboard_game" to play against our agent on a random board.
if __name__ == "__main__":
    mode = choose_mode()
    print("The agent plays in", mode, "mode.\n")
    play(random_board(), None, Agent("AI"), mode)

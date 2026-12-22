#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes the Hinger game played with ASL hand signs for Task 8

The human shows a hand sign to the camera (or types the name of a photo).
sign_reader.py turns the sign into a letter, using the same landmark and
normalisation steps as the training data. This file turns the letter into a
Hinger move: it shows what the move would do, asks the player to confirm it,
and then plays the game with the same rules as keyboard_game.py.

@author: Group D01 (four-person team)
@date:   04/12/2026

"""

import builtins

import pandas as pd

from hinger.game.agent import Agent
from hinger.game.keyboard_game import show_board, random_board, choose_mode, make_state, FakeAgent
from hinger.vision.preprocess import normalise_hand
from hinger.vision.sign_reader import get_move as read_sign, load_model

clean_data_path = "data/csv/cw_data_clean.csv"


def describe(letter, state):
    """Short text saying what a move letter would do on this board."""
    if letter == 'Z':
        return "Z ends the game and you lose"
    cell = state.letter_to_cell(letter)
    if cell is None:
        return "not a move"
    r, c = cell
    if not state.is_active(r, c):
        return "that cell is empty, so it is an illegal move and you lose"
    return "remove a counter from cell (%d, %d), cost %d" % (r, c, state.move_cost(r, c))


def get_move(state):
    """Human's move: read a hand sign, show what it would do, and ask to confirm."""
    while True:
        letter = read_sign()
        if letter is None:
            print("Sign not recognised, try again.")
            continue
        print("Recognised letter", letter, "-", describe(letter, state))
        if input("Use this move? (y/n): ").strip().lower() == "y":
            return letter


def play(state, agentA, agentB, mode="alphabeta"):
    """Plays a whole game. A player that is None is the human, who plays with
    hand signs. Same rules and return value as play() in keyboard_game.py:
    returns (winner name, winner score), or None for a draw."""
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
        print(names[turn] + "'s turn")
        if players[turn] is None:
            letter = get_move(board)
        else:
            letter = players[turn].next_move(board, mode)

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


def tester():
    """Tests for the hand-sign game. Run it from the project folder."""
    # describe()
    s = make_state([(0, 0), (0, 1), (4, 4)])
    assert describe("Z", s) == "Z ends the game and you lose"
    assert "cost 1" in describe("A", s)
    assert "illegal" in describe("C", s)
    assert describe("5", s) == "not a move"

    # the sign reader is replaced by a fake one, and the keyboard by fixed answers
    real_read_sign = read_sign
    real_input = builtins.input
    signs = [None, "C", "A"]  # no sign found, then C, then A
    answers = ["n", "y"]  # reject C, accept A
    globals()["read_sign"] = lambda: signs.pop(0)
    builtins.input = lambda prompt="": answers.pop(0)
    assert get_move(s) == "A"
    assert signs == [] and answers == []

    # a whole game where the human plays by sign: A, then the agent plays B
    signs = ["A"]
    answers = ["y"]
    s = make_state([(0, 0), (0, 1)])
    result = play(s, None, FakeAgent("Q", "B"))
    assert result == ("Q", 100)  # the human paid cost 1, the agent paid 0

    # the human shows Z: the agent wins
    signs = ["Z"]
    answers = ["y"]
    s = make_state([(0, 0), (4, 4)])
    assert play(s, None, FakeAgent("Q", "Y")) == ("Q", 100)

    # the human shows a letter for an empty cell: the agent wins
    signs = ["C"]
    answers = ["y"]
    s = make_state([(0, 0), (4, 4)])
    assert play(s, None, FakeAgent("Q", "Y")) == ("Q", 100)
    globals()["read_sign"] = real_read_sign
    builtins.input = real_input
    print("Game tests passed.")

    # the SVM on all the cleaned data (same preprocessing as sign_reader.py)
    data = pd.read_csv(clean_data_path)
    model = load_model()
    columns = [c for c in data.columns if c[:2] in ("x_", "y_", "z_")]
    correct = 0
    for i in range(len(data)):
        numbers = normalise_hand(data[columns].iloc[i].values)[3:]
        if str(model.predict([numbers])[0]) == data["target"].iloc[i]:
            correct = correct + 1
    percent = 100.0 * correct / len(data)
    print("SVM correct on %d of %d rows (%.1f%%)" % (correct, len(data), percent))
    assert percent > 95

    print("\nAll tests passed.")


# Run "python -m hinger.game.sign_game" to play against our agent with hand signs.
if __name__ == "__main__":
    mode = choose_mode()
    print("The agent plays in", mode, "mode.\n")
    play(random_board(), None, Agent("AI"), mode)

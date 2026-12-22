"""Run the self-tests that the game modules carry."""

import pytest

from hinger.game import agent, keyboard_game, sign_game, state


def test_state():
    state.tester()


def test_agent(capsys):
    agent.tester()  # prints PASS or FAIL for each check instead of raising
    output = capsys.readouterr().out
    assert "[PASS]" in output
    assert "[FAIL]" not in output, output


def test_keyboard_game():
    keyboard_game.tester()


def test_sign_game_and_saved_model():
    sign_game.tester()


def test_window_game():
    pytest.importorskip("tkinter")
    from hinger.game import gui

    gui.tester()

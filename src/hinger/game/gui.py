#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Optional extra: a simple window for the hand-sign Hinger game (Task 8).
The rules, the AI player and the sign reading are the same tested code as
sign_game.py - this file only adds a window on top. Uses tkinter, which comes
with Python, so nothing extra to install. The terminal game is still the main one.

Run from the project folder:  python -m hinger.game.gui

@author: Group D01 (four-person team)
@date:   05/12/2026
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from hinger.game.agent import Agent
from hinger.game.keyboard_game import random_board, make_state
from hinger.game.sign_game import describe
from hinger.vision.extract_landmarks import load_detector
from hinger.vision import sign_reader

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"


class HingerGame:
    """The game itself (no window): board, scores and whose turn it is.
    Same rules as play() in sign_game.py."""

    def __init__(self, state, mode="alphabeta"):
        """Starts a game on a copy of the board. The human is A and moves first."""
        self.board = state.copy()
        self.mode = mode
        self.agent = Agent("AI")
        self.names = ["You", "AI"]
        self.scores = [100, 100]
        self.turn = 0  # 0 = human, 1 = AI
        self.result = None  # text when the game is over
        self.history = []

    def is_over(self):
        """True once there is a result."""
        return self.result is not None

    def play_move(self, letter):
        """Plays one move for the player whose turn it is. Returns a short text."""
        who = self.names[self.turn]
        other = 1 - self.turn

        # Z means giving up, so that player loses
        if letter == 'Z':
            self.result = who + " played Z, so " + self.names[other] + " wins"
            return self.result

        # an illegal move (empty cell, not on the board, None) also loses
        cell = None
        if isinstance(letter, str):
            cell = self.board.letter_to_cell(letter)
        if cell is None or not self.board.is_active(cell[0], cell[1]):
            self.result = who + " made an illegal move (" + str(letter) + "), so " + self.names[other] + " wins"
            return self.result

        # cost and bonus are worked out before the counter is removed
        r, c = cell
        cost = self.board.move_cost(r, c)
        bonus = 0
        if self.board.is_hinger(r, c):
            bonus = 100
        self.board.move(letter)
        self.scores[self.turn] = self.scores[self.turn] - cost + bonus

        text = who + ": " + letter + " (cost " + str(cost)
        if bonus:
            text = text + ", hinger +100"
        text = text + ")"
        self.history.append(text)

        # board empty: the higher score wins
        if self.board.is_empty():
            if self.scores[0] == self.scores[1]:
                self.result = "Draw (" + str(self.scores[0]) + " each)"
            elif self.scores[0] > self.scores[1]:
                self.result = "You win " + str(self.scores[0]) + " to " + str(self.scores[1])
            else:
                self.result = "AI wins " + str(self.scores[1]) + " to " + str(self.scores[0])
        else:
            self.turn = other
        return text

    def ai_move(self):
        """The AI chooses and plays its move."""
        letter = self.agent.next_move(self.board, self.mode)
        return self.play_move(letter)


# colours from our slides and poster
NAVY = "#1B3A4B"
ORANGE = "#E8772E"
PAGE = "#F4F6F7"
CARD = "#FFFFFF"
EMPTY = "#E3E8EB"
TEXT = "#2A3439"
MUTED = "#5E717A"


class HingerWindow:
    """The window: board, scores, camera/photo buttons and the confirm step."""

    def __init__(self, root):
        """Builds all the parts of the window and starts a first game."""
        self.root = root
        self.root.title("Hinger with ASL hand signs - D01")
        self.root.configure(bg=PAGE)
        self.detector = None  # loaded on the first sign, then kept in memory
        self.model = None
        self.pending = None  # letter waiting for "Play it"
        self.set_styles()

        # title bar
        top = tk.Frame(root, bg=NAVY, padx=16, pady=10)
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(top, text="Hinger with ASL hand signs", bg=NAVY, fg="white",
                 font=("Helvetica", 20, "bold")).pack(side="left")
        tk.Label(top, text="Group D01", bg=NAVY, fg="#CADCE3",
                 font=("Helvetica", 13)).pack(side="right")

        left = tk.Frame(root, bg=PAGE, padx=16, pady=14)
        left.grid(row=1, column=0, sticky="n")
        right = tk.Frame(root, bg=PAGE, padx=16, pady=14)
        right.grid(row=1, column=1, sticky="n")

        # score cards: the orange one is the player whose turn it is
        scores = tk.Frame(left, bg=PAGE)
        scores.pack(fill="x", pady=(0, 12))
        self.score_cards = []
        for i, name in enumerate(["You", "AI"]):
            card = tk.Frame(scores, bg=CARD, padx=14, pady=8, highlightthickness=2)
            card.pack(side="left", expand=True, fill="x", padx=(0 if i == 0 else 6, 0))
            tk.Label(card, text=name, bg=CARD, fg=MUTED, font=("Helvetica", 12)).pack(anchor="w")
            number = tk.Label(card, text="100", bg=CARD, fg=NAVY, font=("Helvetica", 24, "bold"))
            number.pack(anchor="w")
            self.score_cards.append((card, number))

        board_frame = tk.Frame(left, bg=PAGE)
        board_frame.pack()
        self.cells = []
        for i in range(25):
            cell = tk.Label(board_frame, width=4, height=2, font=("Helvetica", 17, "bold"),
                            relief="flat", highlightthickness=1)
            cell.grid(row=i // 5, column=i % 5, padx=3, pady=3)
            self.cells.append(cell)
        tk.Label(left, text="Small number = counters in the cell.   Orange = hinger (+100)",
                 bg=PAGE, fg=MUTED, font=("Helvetica", 11)).pack(pady=(8, 0))

        self.status = tk.Label(right, text="", bg=PAGE, fg=NAVY, font=("Helvetica", 15, "bold"),
                               wraplength=280, justify="left")
        self.status.pack(anchor="w", pady=(0, 10))

        self.camera_button = ttk.Button(right, takefocus=False, text="Use camera", style="Main.TButton",
                                        command=self.use_camera)
        self.camera_button.pack(fill="x", pady=2)
        self.photo_button = ttk.Button(right, takefocus=False, text="Choose photo", command=self.choose_photo)
        self.photo_button.pack(fill="x", pady=2)

        # confirm step: same idea as "Use this move? (y/n)" in the terminal game
        box = tk.Frame(right, bg=CARD, padx=12, pady=10, highlightthickness=1,
                       highlightbackground=EMPTY)
        box.pack(fill="x", pady=(12, 0))
        self.confirm_title = tk.Label(box, text="No sign yet", bg=CARD, fg=NAVY,
                                      font=("Helvetica", 14, "bold"))
        self.confirm_title.pack(anchor="w")
        self.confirm_text = tk.Label(box, text="Use the camera or a photo", bg=CARD, fg=MUTED,
                                     wraplength=260, justify="left", font=("Helvetica", 12))
        self.confirm_text.pack(anchor="w", pady=(2, 8))
        buttons = tk.Frame(box, bg=CARD)
        buttons.pack(fill="x")
        self.yes_button = ttk.Button(buttons, takefocus=False, text="Play it", style="Main.TButton",
                                     command=self.confirm_move)
        self.yes_button.pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.no_button = ttk.Button(buttons, takefocus=False, text="Sign again", command=self.cancel_move)
        self.no_button.pack(side="left", expand=True, fill="x", padx=(3, 0))

        tk.Label(right, text="Moves", bg=PAGE, fg=NAVY,
                 font=("Helvetica", 13, "bold")).pack(anchor="w", pady=(14, 2))
        moves_box = tk.Frame(right, bg=CARD, padx=8, pady=6, highlightthickness=1,
                             highlightbackground=EMPTY)
        moves_box.pack(fill="x")
        self.moves = tk.Listbox(moves_box, width=34, height=9, bg=CARD, fg=TEXT, borderwidth=0,
                                highlightthickness=0, font=("Helvetica", 12), activestyle="none")
        self.moves.pack(fill="x")

        self.mode = tk.StringVar(value="alphabeta")
        modes = tk.Frame(right, bg=PAGE)
        modes.pack(anchor="w", pady=(10, 0))
        tk.Label(modes, text="AI mode:", bg=PAGE, fg=MUTED).pack(side="left")
        ttk.Radiobutton(modes, takefocus=False, text="alpha-beta", variable=self.mode, value="alphabeta").pack(side="left")
        ttk.Radiobutton(modes, takefocus=False, text="minimax", variable=self.mode, value="minimax").pack(side="left")
        bottom = tk.Frame(right, bg=PAGE)
        bottom.pack(fill="x", pady=(6, 0))
        ttk.Button(bottom, takefocus=False, text="New game", command=self.new_game).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ttk.Button(bottom, takefocus=False, text="Give up (Z)", command=self.give_up).pack(side="left", expand=True, fill="x", padx=(3, 0))

        self.new_game()

    def set_styles(self):
        """Button colours. The 'clam' theme lets us colour buttons on a Mac too."""
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=7, font=("Helvetica", 12), background=CARD,
                        foreground=NAVY, bordercolor=EMPTY, focusthickness=0)
        style.map("TButton", background=[("disabled", PAGE), ("active", EMPTY)],
                  foreground=[("disabled", "#A0ADB3")])
        style.configure("Main.TButton", font=("Helvetica", 12, "bold"), background=ORANGE,
                        foreground="white", bordercolor=ORANGE)
        style.map("Main.TButton", background=[("disabled", EMPTY), ("active", "#C9611F")],
                  foreground=[("disabled", "#A0ADB3")])
        style.configure("TRadiobutton", background=PAGE, foreground=TEXT)

    def new_game(self):
        """Starts a new game on a random board."""
        self.game = HingerGame(random_board(), self.mode.get())
        self.moves.delete(0, tk.END)
        self.cancel_move()
        self.refresh("Your turn: show a sign")

    def refresh(self, message):
        """Redraws the board, the scores and the status line."""
        board = self.game.board
        for i in range(25):
            r, c = i // 5, i % 5
            if board.is_active(r, c):
                text = LETTERS[i] + "\n" + str(board.grid[r][c])
                if board.is_hinger(r, c):
                    self.cells[i].config(text=text, bg=ORANGE, fg="white", highlightbackground=ORANGE)
                else:
                    self.cells[i].config(text=text, bg=NAVY, fg="white", highlightbackground=NAVY)
            else:
                self.cells[i].config(text=LETTERS[i] + "\n", bg=EMPTY, fg="#B8C2C7",
                                     highlightbackground=EMPTY)
        for i, (card, number) in enumerate(self.score_cards):
            number.config(text=str(self.game.scores[i]))
            on_turn = self.game.turn == i and not self.game.is_over()
            card.config(highlightbackground=ORANGE if on_turn else EMPTY)
        self.status.config(text=message)
        can_sign = self.game.turn == 0 and not self.game.is_over()
        state = "normal" if can_sign else "disabled"
        self.camera_button.config(state=state)
        self.photo_button.config(state=state)

    def load_once(self):
        """Loads the hand detector and the SVM the first time a sign is read."""
        if self.model is None:
            self.status.config(text="Loading the hand detector and the model...")
            self.root.update()
            self.detector = load_detector()
            self.model = sign_reader.load_model()

    def read_sign(self, path):
        """Turns a photo into a letter and shows what the move would do."""
        self.load_once()
        numbers = sign_reader.image_to_features(self.detector, path)
        if numbers is None:
            self.refresh("No hand found. Keep your whole hand and wrist in view.")
            return
        letter = sign_reader.predict_letter(self.model, numbers)
        self.pending = letter
        self.confirm_title.config(text="Recognised: " + letter)
        self.confirm_text.config(text=describe(letter, self.game.board), fg=TEXT)
        self.yes_button.config(state="normal")
        self.no_button.config(state="normal")
        self.refresh("Press Play it to make this move")

    def use_camera(self):
        """Opens the camera window (ENTER = take photo, ESC = cancel)."""
        self.load_once()
        self.status.config(text="Camera open: ENTER takes the photo, ESC cancels")
        self.root.update()
        path = sign_reader.take_snapshot()
        self.root.lift()
        if path is None:
            self.refresh("No photo taken. Try again.")
            return
        self.read_sign(path)

    def choose_photo(self):
        """Lets the player pick a saved photo instead of the camera."""
        start = "data/demo" if os.path.isdir("data/demo") else "."
        path = filedialog.askopenfilename(initialdir=start, title="Choose a photo of a sign",
                                          filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path:
            self.read_sign(path)

    def confirm_move(self):
        """Plays the recognised letter, then lets the AI move."""
        if self.pending is None:
            return
        letter = self.pending
        self.cancel_move()
        self.after_move(self.game.play_move(letter))
        if not self.game.is_over():
            self.refresh("AI is thinking...")
            self.root.after(100, self.ai_turn)

    def cancel_move(self):
        """Clears the recognised letter so the player can sign again."""
        self.pending = None
        self.confirm_title.config(text="No sign yet")
        self.confirm_text.config(text="Use the camera or a photo", fg=MUTED)
        self.yes_button.config(state="disabled")
        self.no_button.config(state="disabled")

    def ai_turn(self):
        """The AI's move, done a moment later so the window can update first."""
        self.after_move(self.game.ai_move())
        if not self.game.is_over():
            self.refresh("Your turn: show a sign")

    def give_up(self):
        """Same as signing Z: the player loses."""
        if self.game.is_over() or self.game.turn != 0:
            return
        self.cancel_move()
        self.after_move(self.game.play_move('Z'))

    def after_move(self, text):
        """Adds the move to the list and shows the result if the game is over."""
        self.moves.insert(tk.END, text)
        self.moves.see(tk.END)
        if self.game.is_over():
            self.refresh(self.game.result)
            messagebox.showinfo("Game over", self.game.result)
        else:
            self.refresh(text)


def tester():
    """Tests the game part (no window or camera needed)."""
    # a hinger move gives +100, minus its cost
    g = HingerGame(make_state([(0, 0), (0, 1), (0, 2)]))
    g.play_move('B')
    assert g.scores[0] == 100 - 2 + 100, g.scores
    assert g.turn == 1
    # an empty cell is illegal and the other player wins
    g = HingerGame(make_state([(0, 0), (4, 4)]))
    g.play_move('C')
    assert g.is_over() and "illegal" in g.result
    # Z loses
    g = HingerGame(make_state([(0, 0), (4, 4)]))
    g.play_move('Z')
    assert g.is_over() and "AI wins" in g.result
    # a full game against the AI ends with a result, and the board passed in never changes
    start = make_state([(0, 0), (0, 1), (4, 4)])
    g = HingerGame(start)
    g.play_move('A')
    while not g.is_over():
        if g.turn == 1:
            g.ai_move()
        else:
            g.play_move(g.board.cell_to_letter(*g.board.active_cells()[0]))
    assert start.is_active(0, 0)
    assert g.board.is_empty() and g.result is not None
    print("GUI game tests passed.")


if __name__ == "__main__":
    root = tk.Tk()
    HingerWindow(root)
    root.mainloop()

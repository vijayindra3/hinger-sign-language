"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes an Agent class for Task 2

@author: Group D01 (four-person team)
@date:   27/11/2026

"""

# Two modes: 'minimax' (fixed depth, our baseline) and 'alphabeta' (pruning,
# hinger moves first and iterative deepening, the default).
# A move is worth 100 for a hinger minus its cost. The board doesn't keep the
# scores, so the search adds them up: a position is worth my points minus the
# opponent's points along that line of play.

import math
import random
import time
from typing import NamedTuple

from hinger.game.state import State

GROUP_NAME = "D01"  # our group name (the agent's default name)
BOARD_SIZE = 5
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"  # move letter of each cell, row by row (Figure 1.2)
HINGER_BONUS = 100


# Board helpers: they work on a copy of State.grid, so the search is fast and
# can never change the real board.

def cell_to_letter(row, col):
    """Convert a board position to its move letter, e.g. (2, 2) -> 'M'."""
    return LETTERS[row * BOARD_SIZE + col]


def letter_to_cell(letter):
    """Convert a move letter to its board position, e.g. 'M' -> (2, 2)."""
    index = LETTERS.index(letter)
    return index // BOARD_SIZE, index % BOARD_SIZE


def find_neighbours(row, col):
    """Return the cells adjacent to (row, col), diagonals included."""
    neighbours = []
    for r in range(row - 1, row + 2):
        for c in range(col - 1, col + 2):
            inside_board = 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE
            if inside_board and (r, c) != (row, col):
                neighbours.append((r, c))
    return neighbours


def build_neighbour_table():
    """Work out the neighbours of every cell once.

    The search needs neighbours thousands of times, so looking them up in
    this table is much faster than calculating them again each time.
    """
    table = {}
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            table[(row, col)] = find_neighbours(row, col)
    return table


NEIGHBOURS = build_neighbour_table()


def copy_grid(grid):
    """Return a copy of the grid. Changing the copy never changes the original."""
    return [list(row) for row in grid]


def count_counters(grid):
    """Total number of counters on the board (= number of moves left)."""
    total = 0
    for row in grid:
        total += sum(row)
    return total


def count_active_neighbours(grid, row, col):
    """The cost of a move on (row, col): how many active cells touch it."""
    count = 0
    for r, c in NEIGHBOURS[(row, col)]:
        if grid[r][c] > 0:
            count += 1
    return count


def remove_counter(grid, row, col):
    """Return a NEW grid with one counter taken from (row, col).

    The grid passed in is not changed.
    """
    new_grid = copy_grid(grid)
    new_grid[row][col] -= 1
    return new_grid


def count_regions(grid):
    """Count the active regions (groups of touching active cells).

    Uses a flood fill: start at an active cell we have not seen yet, then
    visit every active cell connected to it (depth-first, with a stack).
    """
    seen = set()
    regions = 0
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if grid[row][col] > 0 and (row, col) not in seen:
                regions += 1
                seen.add((row, col))
                stack = [(row, col)]
                while stack:
                    r, c = stack.pop()
                    for nr, nc in NEIGHBOURS[(r, c)]:
                        if grid[nr][nc] > 0 and (nr, nc) not in seen:
                            seen.add((nr, nc))
                            stack.append((nr, nc))
    return regions


def is_hinger(grid, row, col):
    """True if (row, col) is a hinger.

    A hinger has exactly one counter, and removing it increases the number
    of active regions (it splits its region into two or more pieces).
    """
    if grid[row][col] != 1:
        return False
    # shortcut: a cell with fewer than 2 active neighbours can't split a region
    if count_active_neighbours(grid, row, col) < 2:
        return False
    regions_before = count_regions(grid)
    regions_after = count_regions(remove_counter(grid, row, col))
    return regions_after > regions_before


def move_gain(grid, row, col):
    """Points the player earns for a move on (row, col): bonus minus cost."""
    bonus = HINGER_BONUS if is_hinger(grid, row, col) else 0
    cost = count_active_neighbours(grid, row, col)
    return bonus - cost


class Move(NamedTuple):
    """One legal move and the points it is worth to the player who makes it.

    A NamedTuple is a tuple whose parts have names, so we can write
    move.gain instead of move[3].
    """
    letter: str
    row: int
    col: int
    gain: int


def possible_moves(grid):
    """List every legal move (one per cell with a counter), best-looking first.

    Moves are sorted by gain, so hingers come first and then the cheapest
    moves. Alpha-beta prunes much more when good moves are tried first.
    Python's sort keeps equal items in their original order, so moves with
    the same gain stay in A-Y order. This means both modes always break
    ties the same way.
    """
    moves = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if grid[row][col] > 0:
                gain = move_gain(grid, row, col)
                moves.append(Move(cell_to_letter(row, col), row, col, gain))
    moves.sort(key=lambda move: move.gain, reverse=True)  # biggest gain first
    return moves


class Agent:
    """A computer player for Hinger. It also remembers how many positions
    it checked and how deep it searched, for the tests."""

    def __init__(self, name=GROUP_NAME):
        """Sets the agent's name, its two modes and the search settings."""
        self.name = name
        self.modes = ["minimax", "alphabeta"]

        # bigger values = stronger but slower
        self.minimax_depth = 3
        self.time_limit = 1.5

        # numbers from the last search (the tester prints them)
        self.nodes_checked = 0
        self.depth_reached = 0

        # when the current alpha-beta search must stop (None = no limit)
        self._deadline = None

    def __str__(self):
        """Short description of the agent."""
        return f"Agent '{self.name}' (modes: {', '.join(self.modes)})"

    def next_move(self, state, mode="alphabeta"):
        """Chooses a move ('A'-'Y') for this board, or None if the board is empty.
        The board passed in is never changed, and the agent never plays 'Z'."""
        if mode not in self.modes:
            raise ValueError(f"Unknown mode '{mode}'. Choose one of: {self.modes}")

        # work on a copy so the real board never changes
        grid = copy_grid(state.grid)
        self.nodes_checked = 0
        self.depth_reached = 0

        if count_counters(grid) == 0:
            return None
        if mode == "minimax":
            return self._play_minimax(grid)
        return self._play_alphabeta(grid)

    def _play_minimax(self, grid):
        """'minimax' mode: look a fixed number of moves ahead."""
        letter, _ = self.best_move_at_depth(grid, self.minimax_depth, use_pruning=False)
        self.depth_reached = min(self.minimax_depth, count_counters(grid))
        return letter

    def _play_alphabeta(self, grid):
        """'alphabeta' mode: iterative deepening.

        Search 1 move ahead, then 2, then 3, ... until the time limit runs out.
        We use a time limit instead of a fixed depth because the lab PCs may
        be slower than ours. If the time runs out in the middle of a depth,
        that unfinished search is ignored and we keep the move from the
        deepest search that finished. We stop early once the search reaches
        the end of the game, because there is nothing deeper to look at.
        """
        moves_left = count_counters(grid)
        best_letter = possible_moves(grid)[0].letter  # backup, in case even depth 1 runs out of time
        self._deadline = time.perf_counter() + self.time_limit

        for depth in range(1, moves_left + 1):
            letter, _ = self.best_move_at_depth(grid, depth, use_pruning=True)
            if self._time_is_up():
                break  # this depth did not finish, so ignore its answer
            best_letter = letter
            self.depth_reached = depth

        self._deadline = None  # later searches start with no time limit
        return best_letter

    def _time_is_up(self):
        """True if alpha-beta has used all of its thinking time for this move."""
        return self._deadline is not None and time.perf_counter() > self._deadline

    def best_move_at_depth(self, grid, depth, use_pruning=True):
        """Search `depth` moves ahead and return (best letter, its value).

        The value is "my points - opponent's points" over the moves searched.
        Ties go to the move that comes first in possible_moves() order, in
        both modes, so minimax and alpha-beta always pick the same move.
        The tester also calls this directly to compare the two modes fairly.
        """
        best_letter = None
        best_value = -math.inf
        for move in possible_moves(grid):
            child = remove_counter(grid, move.row, move.col)
            if use_pruning:
                # alpha = best value found so far, only moves that could beat it need exact values
                value = self._alphabeta(child, depth - 1, alpha=best_value, beta=math.inf,
                                        my_turn=False, score=move.gain)
            else:
                value = self._minimax(child, depth - 1, my_turn=False, score=move.gain)

            # only a strictly better value replaces the best move, so ties go to the move tried first
            if value > best_value:
                best_value = value
                best_letter = move.letter
        return best_letter, best_value

    def _minimax(self, grid, depth, my_turn, score):
        """Plain depth-limited minimax. score is my points minus the opponent's
        so far on this line; returns the best difference MAX can be sure of."""
        self.nodes_checked += 1
        if depth == 0:
            return score
        moves = possible_moves(grid)
        if not moves:  # board empty: game over
            return score

        if my_turn:
            best = -math.inf
            for move in moves:
                child = remove_counter(grid, move.row, move.col)
                value = self._minimax(child, depth - 1, False, score + move.gain)
                best = max(best, value)
        else:
            best = math.inf
            for move in moves:
                child = remove_counter(grid, move.row, move.col)
                value = self._minimax(child, depth - 1, True, score - move.gain)
                best = min(best, value)
        return best

    def _alphabeta(self, grid, depth, alpha, beta, my_turn, score):
        """Minimax with alpha-beta pruning. Returns the same value as _minimax.

        alpha is the best score MAX is already sure of, beta the best (lowest)
        score MIN is already sure of.
        Once alpha >= beta, the other player will never let the game reach
        this position, so the remaining moves here can be skipped (pruned).
        """
        self.nodes_checked += 1
        if depth == 0 or self._time_is_up():
            return score  # if time is up this answer is ignored anyway
        moves = possible_moves(grid)  # best-looking moves first -> more pruning
        if not moves:
            return score

        if my_turn:
            best = -math.inf
            for move in moves:
                child = remove_counter(grid, move.row, move.col)
                value = self._alphabeta(child, depth - 1, alpha, beta, False, score + move.gain)
                best = max(best, value)
                alpha = max(alpha, best)
                if alpha >= beta:
                    break  # MIN already has a better option elsewhere
        else:
            best = math.inf
            for move in moves:
                child = remove_counter(grid, move.row, move.col)
                value = self._alphabeta(child, depth - 1, alpha, beta, True, score - move.gain)
                best = min(best, value)
                beta = min(beta, best)
                if alpha >= beta:
                    break  # MAX already has a better option elsewhere
        return best


# Tests: each test_...() checks one thing and prints PASS or FAIL.

# Board s1 from Figure 1.1 of the coursework specification.
S1_GRID = [
    [1, 1, 0, 0, 1],
    [1, 1, 0, 0, 0],
    [0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1],
]

EMPTY_GRID = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
]


def check(passed, description):
    """Print PASS or FAIL for one check."""
    result = "PASS" if passed else "FAIL"
    print(f"  [{result}] {description}")


def random_grid(rng, fill=0.5):
    """A random 5x5 board where each cell has a counter with probability `fill`."""
    grid = []
    for _ in range(BOARD_SIZE):
        row = []
        for _ in range(BOARD_SIZE):
            row.append(1 if rng.random() < fill else 0)
        grid.append(row)
    return grid


def play_test_game(grid, first_player, second_player):
    """Play one game to the end and return (first player's score, second's score).

    Each player is a function that takes a grid and returns a move letter.
    This is a small game loop just for testing; the real one is keyboard_game.py.
    """
    players = [first_player, second_player]
    scores = [100, 100]
    turn = 0  # 0 = first player, 1 = second player
    while count_counters(grid) > 0:
        letter = players[turn](grid)
        row, col = letter_to_cell(letter)
        scores[turn] += move_gain(grid, row, col)
        grid = remove_counter(grid, row, col)
        turn = 1 - turn  # swap players
    return scores[0], scores[1]


def measure_search(agent, grid, depth, use_pruning):
    """Run one fixed-depth search. Returns (move, value, positions checked, seconds)."""
    agent.nodes_checked = 0
    start = time.perf_counter()
    letter, value = agent.best_move_at_depth(grid, depth, use_pruning)
    seconds = time.perf_counter() - start
    return letter, value, agent.nodes_checked, seconds


def test_board_s1():
    """Test 1: on board s1 from the spec, the best first move is M in both modes."""
    print("\nTest 1: board s1 from Figure 1.1")
    agent = Agent()
    sa = State(S1_GRID)
    print(sa)
    for mode in agent.modes:
        start = time.perf_counter()
        move = agent.next_move(sa, mode)
        seconds = time.perf_counter() - start
        print(f"  {mode}: plays {move} (looked {agent.depth_reached} moves ahead, "
              f"{agent.nodes_checked:,} positions, {seconds:.2f} s)")
        check(move == "M", f"{mode} picks M on s1")


def test_empty_board():
    """Test 2: on an empty board no move is possible, so next_move returns None."""
    print("\nTest 2: empty board")
    agent = Agent()
    empty = State(EMPTY_GRID)
    for mode in agent.modes:
        move = agent.next_move(empty, mode)
        check(move is None, f"{mode} returns None on an empty board")


def test_random_boards(rng):
    """Test 3: on random boards the move is always on a cell with a counter,
    and the agent never changes the State it was given."""
    print("\nTest 3: 30 random boards")
    agent = Agent()
    agent.time_limit = 0.2  # keep the test quick
    all_moves_legal = True
    state_unchanged = True

    for _ in range(30):
        grid = random_grid(rng, fill=rng.uniform(0.2, 0.9))
        if count_counters(grid) == 0:
            continue  # empty board: already covered by test 2
        state = State(grid)
        grid_before = copy_grid(state.grid)

        for mode in agent.modes:
            move = agent.next_move(state, mode)
            row, col = letter_to_cell(move)
            if state.grid[row][col] == 0:
                all_moves_legal = False

        if state.grid != grid_before:
            state_unchanged = False

    check(all_moves_legal, "every move is on a cell with a counter (never 'Z' or an empty cell)")
    check(state_unchanged, "the State passed in is never changed")


def test_minimax_vs_alphabeta(rng):
    """Test 4: at the same depth, alpha-beta picks the same move as minimax
    but checks fewer positions. The printed table is for our slides."""
    print("\nTest 4: minimax vs alpha-beta at the same depth")
    agent = Agent()
    boards = [
        ("s1", S1_GRID, 5),
        ("random 1", random_grid(rng, fill=0.6), 4),
        ("random 2", random_grid(rng, fill=0.6), 4),
        ("random 3", random_grid(rng, fill=0.6), 4),
    ]
    print(f"  {'board':<10}{'depth':>6}{'move':>6}{'minimax':>18}{'alpha-beta':>18}")

    same_moves = True
    fewer_positions = True
    for board_name, grid, depth in boards:
        minimax_move, minimax_value, minimax_positions, minimax_seconds = \
            measure_search(agent, grid, depth, use_pruning=False)
        alphabeta_move, alphabeta_value, alphabeta_positions, alphabeta_seconds = \
            measure_search(agent, grid, depth, use_pruning=True)

        if minimax_move != alphabeta_move or minimax_value != alphabeta_value:
            same_moves = False
        if alphabeta_positions > minimax_positions:
            fewer_positions = False

        minimax_text = f"{minimax_positions:,} / {minimax_seconds:.2f}s"
        alphabeta_text = f"{alphabeta_positions:,} / {alphabeta_seconds:.2f}s"
        print(f"  {board_name:<10}{depth:>6}{alphabeta_move:>6}{minimax_text:>18}{alphabeta_text:>18}")

    check(same_moves, "alpha-beta picks the same move (and value) as minimax")
    check(fewer_positions, "alpha-beta checks fewer positions than minimax")


def test_full_games(rng):
    """Test 5: play whole games against a random player and a greedy player.

    Some boards are a forced loss for one seat even with perfect play, so we
    do not expect 100% wins. Instead every board is played twice with the
    seats swapped (so a lucky board cancels out), and we check that the
    agent scores more points than the opponent overall.
    """
    print("\nTest 5: full games (agent in 'alphabeta' mode, 0.2 s per move)")
    agent = Agent()
    agent.time_limit = 0.2  # keep the test quick

    # each player is a function: board in, move letter out
    def agent_player(grid):
        """Our agent, as a test player."""
        return agent.next_move(State(grid))

    def random_player(grid):
        """Picks any legal move at random."""
        return rng.choice(possible_moves(grid)).letter

    def greedy_player(grid):
        """Takes the move worth the most points right now."""
        return possible_moves(grid)[0].letter  # most points right now, no look-ahead

    opponents = [("random", random_player), ("greedy", greedy_player)]
    for opponent_name, opponent in opponents:
        differences = []  # agent's points minus opponent's points, per game
        for _ in range(5):
            grid = random_grid(rng, fill=0.5)
            agent_score, opponent_score = play_test_game(grid, agent_player, opponent)
            differences.append(agent_score - opponent_score)
            opponent_score, agent_score = play_test_game(grid, opponent, agent_player)
            differences.append(agent_score - opponent_score)

        wins = draws = losses = 0
        for difference in differences:
            if difference > 0:
                wins += 1
            elif difference == 0:
                draws += 1
            else:
                losses += 1
        total = sum(differences)

        print(f"  vs {opponent_name}: won {wins}, drew {draws}, lost {losses} "
              f"(of {len(differences)}); total points difference {total:+d}")
        check(total > 0, f"agent outscores the {opponent_name} player on the same boards")


def test_perfect_play_s1():
    """Test 6 (fun fact for the slides): searching s1 all the way to the end
    of the game shows that M wins by 99, while Y (Alice's move in the spec)
    loses by 95 against perfect play."""
    print("\nTest 6: perfect play from s1 (searching to the end of the game)")
    agent = Agent()
    moves_left = count_counters(S1_GRID)

    best_move, best_value = agent.best_move_at_depth(S1_GRID, moves_left)
    print(f"  best move {best_move} wins by {best_value} points "
          f"({agent.nodes_checked:,} positions checked)")
    check(best_move == "M" and best_value == 99, "M is the best move and wins by 99")

    # Value of Y = what Y earns now - the best the opponent can do afterwards.
    row, col = letter_to_cell("Y")
    board_after_y = remove_counter(S1_GRID, row, col)
    _, opponent_best = agent.best_move_at_depth(board_after_y, moves_left - 1)
    y_value = move_gain(S1_GRID, row, col) - opponent_best
    print(f"  move Y is worth {y_value} points")
    check(y_value == -95, "Y loses by 95")


def test_unknown_mode():
    """Test 7: asking for a mode that does not exist gives a clear error."""
    print("\nTest 7: unknown mode")
    agent = Agent()
    try:
        agent.next_move(State(S1_GRID), "random")
        check(False, "an unknown mode raises ValueError")
    except ValueError:
        check(True, "an unknown mode raises ValueError")


def tester():
    """Run every test for the agent."""
    print(Agent())
    rng = random.Random(2026)  # fixed seed: the same "random" boards every run
    test_board_s1()
    test_empty_board()
    test_random_boards(rng)
    test_minimax_vs_alphabeta(rng)
    test_full_games(rng)
    test_perfect_play_s1()
    test_unknown_mode()


if __name__ == "__main__":
    tester()

# Adversarial Search (Connect Four)
# Depth-limited Minimax with heuristic evaluation and Alpha-Beta Pruning.
# Run this file with: python connect_four_minimax.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import time


# Step 1 — Environment + Initial State S0
ROWS, COLS = 6, 7


def initial_state():
    """Return an empty 6x7 Connect Four board."""
    return np.zeros((ROWS, COLS), dtype=int)


S0 = initial_state()
print(f"S0 — {ROWS}x{COLS} board, all zeros:")
print(S0)


# Step 2 — Formal Game Functions
# 0 = empty, 1 = RED (Maximizer), -1 = YELLOW (Minimizer)

def PLAYER(board):
    """Red moves first; players alternate by piece count."""
    return 1 if np.sum(board == 1) == np.sum(board == -1) else -1


def ACTIONS(board):
    """Return columns whose top cell is empty."""
    return [c for c in range(COLS) if board[0, c] == 0]


def RESULT(board, col):
    """Drop the current player's piece into a column; return a copied board."""
    if col not in ACTIONS(board):
        raise ValueError(f"Column {col} is full or invalid.")

    new_board = board.copy()
    player = PLAYER(board)
    for r in range(ROWS - 1, -1, -1):
        if new_board[r, col] == 0:
            new_board[r, col] = player
            break
    return new_board


def _winner(board):
    """Return 1 for Red, -1 for Yellow, or None if there is no winner."""
    for player in [1, -1]:
        # Horizontal
        for r in range(ROWS):
            for c in range(COLS - 3):
                if np.all(board[r, c:c + 4] == player):
                    return player

        # Vertical
        for c in range(COLS):
            for r in range(ROWS - 3):
                if np.all(board[r:r + 4, c] == player):
                    return player

        # Diagonal down-right
        for r in range(ROWS - 3):
            for c in range(COLS - 3):
                if all(board[r + i, c + i] == player for i in range(4)):
                    return player

        # Diagonal up-right
        for r in range(3, ROWS):
            for c in range(COLS - 3):
                if all(board[r - i, c + i] == player for i in range(4)):
                    return player

    return None


def TERMINAL(board):
    """Return True if a player has won or no legal moves remain."""
    return _winner(board) is not None or len(ACTIONS(board)) == 0


def UTILITY(board):
    """Return +1 for Red, -1 for Yellow, and 0 for a draw."""
    winner = _winner(board)
    return winner if winner is not None else 0


# Sanity check: Red wins vertically in column 3
test = initial_state()
for _ in range(4):
    test = RESULT(test, 3)  # Red
    test = RESULT(test, 0)  # Yellow

print("\nTest board (Red wins vertically in column 3):")
print(test)
print("TERMINAL:", TERMINAL(test))
print("UTILITY:", UTILITY(test), "<- Red wins (+1)")


# Step 3 — Heuristic Evaluation
def _score_window(window, player):
    """Score one group of four cells from the given player's perspective."""
    opponent = -player
    player_count = int(np.sum(window == player))
    opponent_count = int(np.sum(window == opponent))
    empty_count = int(np.sum(window == 0))

    if player_count == 4:
        return 100
    if player_count == 3 and empty_count == 1:
        return 5
    if player_count == 2 and empty_count == 2:
        return 2
    if opponent_count == 3 and empty_count == 1:
        return -4
    return 0


def heuristic(board):
    """Estimate the board value from Red's (1) perspective."""
    score = 0
    player = 1

    # Center-column bonus
    score += int(np.sum(board[:, COLS // 2] == player)) * 3

    # Horizontal windows
    for r in range(ROWS):
        for c in range(COLS - 3):
            score += _score_window(board[r, c:c + 4], player)

    # Vertical windows
    for c in range(COLS):
        for r in range(ROWS - 3):
            score += _score_window(board[r:r + 4, c], player)

    # Diagonal down-right windows
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            window = np.array([board[r + i, c + i] for i in range(4)])
            score += _score_window(window, player)

    # Diagonal up-right windows
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            window = np.array([board[r - i, c + i] for i in range(4)])
            score += _score_window(window, player)

    return score


print(f"\nheuristic(S0) = {heuristic(S0)} <- neutral empty board")


# Step 4 — Visualization
def draw_board(ax, board, title=""):
    ax.clear()
    ax.set_xlim(0, COLS)
    ax.set_ylim(-0.6, ROWS)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0, 0), COLS, ROWS,
            boxstyle="round,pad=0.05",
            color="#1d4ed8",
            zorder=0
        )
    )

    for r in range(ROWS):
        for c in range(COLS):
            cx = c + 0.5
            cy = (ROWS - 1 - r) + 0.5

            color = "#dbeafe"  # Empty
            if board[r, c] == 1:
                color = "#ef4444"  # Red
            elif board[r, c] == -1:
                color = "#fbbf24"  # Yellow

            ax.add_patch(Circle((cx, cy), 0.4, color=color, zorder=1))

    for c in range(COLS):
        ax.text(
            c + 0.5, -0.35, str(c),
            ha="center", va="center",
            fontsize=9, color="#6b7280"
        )

    if title:
        ax.set_title(title, fontsize=12, pad=6)


# Display the initial board
fig, ax = plt.subplots(figsize=(6, 4))
draw_board(ax, S0, "Initial Connect Four Board")
plt.tight_layout()
plt.show()


# Human vs Human — Example Board
example_board = initial_state()
for column in [3, 2, 3, 2, 4, 2]:
    example_board = RESULT(example_board, column)

print("\nExample board (1 = Red, -1 = Yellow, 0 = empty):")
print(example_board)

fig, ax = plt.subplots(figsize=(6, 4))
draw_board(ax, example_board, "Example Connect Four Position")
plt.tight_layout()
plt.show()


# Step 5 — Depth-Limited Minimax with Alpha-Beta Pruning
# Search center columns first to improve pruning.
_COL_ORDER = sorted(range(COLS), key=lambda col: abs(col - COLS // 2))
nodes_visited = 0


def minimax(board, depth, alpha, beta, maximizing):
    """Return (evaluation, best_column) using Minimax and Alpha-Beta Pruning."""
    global nodes_visited
    nodes_visited += 1

    # Terminal states take priority over heuristic estimates.
    if TERMINAL(board):
        return UTILITY(board) * 1_000_000, None

    # Evaluate when the depth limit is reached.
    if depth == 0:
        return heuristic(board), None

    valid_cols = [col for col in _COL_ORDER if col in ACTIONS(board)]
    if not valid_cols:
        return heuristic(board), None

    if maximizing:  # Red — Maximizer
        best_score = -float("inf")
        best_col = valid_cols[0]

        for col in valid_cols:
            score, _ = minimax(
                RESULT(board, col), depth - 1, alpha, beta, False
            )
            if score > best_score:
                best_score, best_col = score, col

            alpha = max(alpha, best_score)
            if alpha >= beta:
                break

        return best_score, best_col

    else:  # Yellow — Minimizer
        best_score = float("inf")
        best_col = valid_cols[0]

        for col in valid_cols:
            score, _ = minimax(
                RESULT(board, col), depth - 1, alpha, beta, True
            )
            if score < best_score:
                best_score, best_col = score, col

            beta = min(beta, best_score)
            if alpha >= beta:
                break

        return best_score, best_col


# Find a move for Red from the initial state
nodes_visited = 0
start_time = time.perf_counter()

score, chosen_column = minimax(
    S0,
    depth=4,
    alpha=-float("inf"),
    beta=float("inf"),
    maximizing=True
)

elapsed = time.perf_counter() - start_time

print(f"\nBest column for Red: {chosen_column}")
print(f"Evaluation score: {score}")
print(f"Search nodes visited: {nodes_visited}")
print(f"Search time: {elapsed:.4f} seconds")


# Step 6 — Apply the Selected Move and Visualize
next_board = RESULT(S0, chosen_column)
print("\nBoard after Red's selected move:")
print(next_board)

fig, ax = plt.subplots(figsize=(6, 4))
draw_board(ax, next_board, f"Red plays column {chosen_column}")
plt.tight_layout()
plt.show()

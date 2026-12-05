# Tic-Tac-Toe — Minimax Algorithm
# Run this file with: python tic_tac_toe_minimax.py
# In Jupyter, you can paste the sections into separate cells.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


# Step 1 — Environment + Initial State S0
def initial_state():
    """Return an empty 3x3 Tic-Tac-Toe board."""
    return np.zeros((3, 3), dtype=int)


S0 = initial_state()
print("S0 (initial state):")
print(S0)


# Step 2 — Formal Game Functions
# 0 = empty, 1 = X (Maximizer), -1 = O (Minimizer)

def PLAYER(board):
    """X moves first; players alternate."""
    x_count = np.sum(board == 1)
    o_count = np.sum(board == -1)
    return 1 if x_count == o_count else -1


def ACTIONS(board):
    """Return all empty cells as legal (row, column) actions."""
    return [(r, c) for r in range(3) for c in range(3) if board[r, c] == 0]


def RESULT(board, action):
    """Return a new board after the current player makes an action."""
    r, c = action
    new_board = board.copy()
    new_board[r, c] = PLAYER(board)
    return new_board


def _winner(board):
    """Return 1 if X wins, -1 if O wins, or None if there is no winner."""
    for p in [1, -1]:
        for i in range(3):
            if np.all(board[i, :] == p) or np.all(board[:, i] == p):
                return p
        if board[0, 0] == board[1, 1] == board[2, 2] == p:
            return p
        if board[0, 2] == board[1, 1] == board[2, 0] == p:
            return p
    return None


def TERMINAL(board):
    """Return True if there is a winner or the board is full."""
    return _winner(board) is not None or len(ACTIONS(board)) == 0


def UTILITY(board):
    """Return +1 for an X win, -1 for an O win, and 0 for a draw."""
    winner = _winner(board)
    return winner if winner is not None else 0


# Quick sanity check
test = np.array([
    [1, 1, 1],
    [0, -1, -1],
    [0, 0, 0]
])
print("\nTest board:")
print(test)
print("TERMINAL:", TERMINAL(test))
print("UTILITY:", UTILITY(test), "<- X wins (+1)")
print("PLAYER(S0):", "X" if PLAYER(S0) == 1 else "O")


# Step 3 — Visualization Helper
def draw_board(ax, board, title=""):
    ax.clear()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#f7f7f7")

    # Draw grid lines
    for i in range(1, 3):
        ax.axvline(i, color="#333333", lw=2)
        ax.axhline(i, color="#333333", lw=2)

    # Draw X and O pieces
    for r in range(3):
        for c in range(3):
            cx, cy = c + 0.5, 2.5 - r
            if board[r, c] == 1:
                ax.plot(
                    [cx - 0.3, cx + 0.3],
                    [cy - 0.3, cy + 0.3],
                    color="#2563eb",
                    lw=4,
                    solid_capstyle="round"
                )
                ax.plot(
                    [cx - 0.3, cx + 0.3],
                    [cy + 0.3, cy - 0.3],
                    color="#2563eb",
                    lw=4,
                    solid_capstyle="round"
                )
            elif board[r, c] == -1:
                circle = Circle(
                    (cx, cy),
                    0.3,
                    fill=False,
                    edgecolor="#dc2626",
                    lw=4
                )
                ax.add_patch(circle)

    if title:
        ax.set_title(title, fontsize=13, pad=8)


# Display the initial board
fig0, ax0 = plt.subplots(figsize=(3, 3))
draw_board(ax0, S0, "S0 — initial state")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(3, 3))
draw_board(ax, S0, "Initial Tic-Tac-Toe Board")
plt.tight_layout()
plt.show()


# Step 4 — Minimax Algorithm
def minimax(board):
    """
    Return (value, best_action).
    value: +1 (X win), 0 (draw), -1 (O win), assuming optimal play.
    best_action: (row, column), or None for a terminal board.
    """
    if TERMINAL(board):
        return UTILITY(board), None

    player = PLAYER(board)

    if player == 1:  # X — Maximizer
        best_val = -float("inf")
        best_action = None
        for action in ACTIONS(board):
            value, _ = minimax(RESULT(board, action))
            if value > best_val:
                best_val, best_action = value, action
        return best_val, best_action

    else:  # O — Minimizer
        best_val = float("inf")
        best_action = None
        for action in ACTIONS(board):
            value, _ = minimax(RESULT(board, action))
            if value < best_val:
                best_val, best_action = value, action
        return best_val, best_action


value, action = minimax(S0)
print(f"\nFrom S0: best move = {action}, minimax value = {value}")
print("(value 0 means perfect play leads to a draw)")


# Human vs Minimax AI — Example Game State
example_board = np.array([
    [-1, 0, 0],
    [0, 1, 0],
    [0, 0, 0]
])

print("\nExample board (1 = X, -1 = O, 0 = empty):")
print(example_board)
print("Next player:", "X" if PLAYER(example_board) == 1 else "O")

fig, ax = plt.subplots(figsize=(3, 3))
draw_board(ax, example_board, "Example Position")
plt.tight_layout()
plt.show()

value, best_move = minimax(example_board)
print(f"Minimax best move: {best_move}")
print(
    "Minimax outcome with optimal play:",
    value,
    "(+1 = X win, 0 = draw, -1 = O win)"
)


# Minimax Evaluation of Available Moves
mid = np.array([
    [1, 0, 0],
    [0, 0, 0],
    [-1, 0, 0]
])

print(f"\nCurrent player: {'X' if PLAYER(mid) == 1 else 'O'}")
print()
print(f"{'Action':>10}  {'Minimax val':>12}  Interpretation")
print("-" * 48)

for action in ACTIONS(mid):
    value, _ = minimax(RESULT(mid, action))
    interpretation = "X wins" if value == 1 else ("draw" if value == 0 else "O wins")
    print(f"  {str(action):>8}  {value:>12}  {interpretation}")

best_val, best_move = minimax(mid)
print(f"\n=> Minimax picks {best_move} (guarantees value = {best_val})")

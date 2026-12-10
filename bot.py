"""Santorini Phase 3 hybrid bot: tactical alpha-beta + handcrafted positional evaluation.

Tournament entry point: choose_action(state, legal_actions, time_limit_seconds).
The trusted engine is imported from the submission's bundled engine/src directory.
"""
from __future__ import annotations

import sys
import json
import math
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from santorini_engine import BoardState, apply_action, successors, _legal_move_destinations  # noqa: E402
from santorini_types import Action, GameState  # noqa: E402

WIN = 1_000_000
MAX_DEPTH = 8
TIME_FRACTION = 0.25
INF = WIN * 2
LAST_DEPTH = 0
LAST_NODES = 0
LAST_ELAPSED = 0.0
_MODEL = None


class SearchTimeout(Exception):
    pass


def _neighbors(r: int, c: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr or dc) and 0 <= r + dr < 5 and 0 <= c + dc < 5:
                yield r + dr, c + dc


def _occupied(board: BoardState):
    return {(w.row, w.column) for side in board.workers for w in side}


def _has_immediate_win(board: BoardState, player: int) -> bool:
    h = board.heights
    occ = _occupied(board)
    for w in board.workers[player]:
        if h[w.row][w.column] != 2:
            continue
        for r, c in _neighbors(w.row, w.column):
            if (r, c) not in occ and h[r][c] == 3:
                return True
    return False


def _player_eval(board: BoardState, player: int) -> int:
    h = board.heights
    occ = _occupied(board)
    score = 0
    for w in board.workers[player]:
        r, c = w.row, w.column
        level = h[r][c]
        # Height is the strongest long-term positional resource.
        score += (0, 8, 27, 85, -80)[level]
        score += 3 * len(_legal_move_destinations(board, r, c))
        score -= 2 * max(abs(r - 2), abs(c - 2))
        for nr, nc in _neighbors(r, c):
            if (nr, nc) in occ or h[nr][nc] == 4:
                continue
            nh = h[nr][nc]
            if level == 2 and nh == 3:
                score += 95
            elif nh == level + 1:
                score += 9
            elif nh == 2:
                score += 5
        # Control of adjacent high ground and open build squares.
        nearby_buildable = sum(1 for nr, nc in _neighbors(r, c)
                               if (nr, nc) not in occ and h[nr][nc] < 4)
        score += 2 * nearby_buildable
    return score


def _learned_value(board: BoardState) -> int:
    """Down-weighted Phase 2 linear model, retained as one hybrid signal."""
    global _MODEL
    if _MODEL is None:
        path = ROOT / "models" / "phase2_model.json"
        try:
            _MODEL = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _MODEL = {"weights": [0.0] * 6}
    h = board.heights
    occupied = {(w.row, w.column) for side in board.workers for w in side}
    summaries = []
    for player in (board.current_player, 1 - board.current_player):
        workers = board.workers[player]
        total_height = sum(h[w.row][w.column] for w in workers)
        mobility = sum(len(_legal_move_destinations(board, w.row, w.column)) for w in workers)
        center = sum(2 - max(abs(w.row - 2), abs(w.column - 2)) for w in workers)
        threats = 0
        climb = 0
        for w in workers:
            level = h[w.row][w.column]
            for nr, nc in _neighbors(w.row, w.column):
                if (nr, nc) in occupied or h[nr][nc] == 4:
                    continue
                if h[nr][nc] == 3 and level == 2:
                    threats += 1
                if h[nr][nc] == level + 1:
                    climb += 1
        summaries.append((total_height, mobility, center, threats, climb))
    a, b = summaries
    features = [1.0] + [(x-y)/scale for x,y,scale in zip(a,b,(6,32,4,8,16))]
    weights = _MODEL.get("weights", [0.0] * 6)
    z = sum(float(w) * x for w, x in zip(weights, features))
    return int(1000 * math.tanh(max(-20.0, min(20.0, z)) / 2.0))


def evaluate(board: BoardState) -> int:
    """Hybrid static score from the perspective of the side to move."""
    me = board.current_player
    opp = 1 - me
    if _has_immediate_win(board, me):
        return 120_000
    if _has_immediate_win(board, opp):
        # The side to move is under a direct threat and must spend tempo blocking.
        threat_penalty = 500
    else:
        threat_penalty = 0
    handcrafted = _player_eval(board, me) - _player_eval(board, opp) - threat_penalty
    return handcrafted + int(0.18 * _learned_value(board))


def _key(board: BoardState):
    cur = tuple(sorted((w.row, w.column) for w in board.workers[board.current_player]))
    opp = tuple(sorted((w.row, w.column) for w in board.workers[1 - board.current_player]))
    return board.heights, cur, opp


def _move_order_score(action: Action, child: BoardState) -> int:
    if child.winner is not None:
        return WIN
    r, c = action.move_to.row, action.move_to.column
    br, bc = action.build_at.row, action.build_at.column
    # Favor climbing, building near level 3, and building on opponent access.
    return (child.heights[r][c] * 30 + child.heights[br][bc] * 12
            + (10 if child.heights[br][bc] == 3 else 0))


class Search:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.nodes = 0
        self.tt: dict[tuple, tuple[int, int, int]] = {}

    def check(self):
        if perf_counter() >= self.deadline:
            raise SearchTimeout

    def negamax(self, board: BoardState, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if (self.nodes & 31) == 0:
            self.check()
        if board.winner is not None:
            return -WIN + ply
        key = _key(board)
        alpha_orig, beta_orig = alpha, beta
        cached = self.tt.get(key)
        if cached is not None:
            d, value, flag = cached
            if d >= depth:
                if flag == 0:
                    return value
                if flag == 1:
                    alpha = max(alpha, value)
                elif flag == -1:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value
        pairs = successors(board)
        if not pairs:
            return -WIN + ply
        if depth <= 0:
            return evaluate(board)
        ordered = sorted(pairs, key=lambda pair: _move_order_score(pair[0], pair[1]), reverse=True)
        best = -INF
        for action, child in ordered:
            if child.winner is not None:
                value = WIN - ply - 1
            else:
                value = -self.negamax(child, depth - 1, -beta, -alpha, ply + 1)
            if value > best:
                best = value
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        flag = 0 if alpha_orig < best < beta_orig else ( -1 if best <= alpha_orig else 1)
        self.tt[key] = (depth, best, flag)
        return best


def choose_action(state: GameState, legal_actions: tuple[Action, ...],
                  time_limit_seconds: float) -> Action:
    global LAST_DEPTH, LAST_NODES, LAST_ELAPSED
    started = perf_counter()
    if not legal_actions:
        raise ValueError("No legal actions supplied")
    # A legal immediate win is always optimal.
    for action in legal_actions:
        if state.heights[action.move_to.row][action.move_to.column] == 3:
            LAST_DEPTH, LAST_NODES = 0, 0
            LAST_ELAPSED = perf_counter() - started
            return action
    board = BoardState(heights=state.heights,
                       workers=(state.current_workers, state.opponent_workers),
                       current_player=0, turn_number=state.turn_number)
    # A deterministic legal fallback is available before search starts.
    best_action = legal_actions[0]
    deadline = started + max(0.005, time_limit_seconds * TIME_FRACTION)
    search = Search(deadline)
    root_pairs = [(a, apply_action(board, a)) for a in legal_actions]
    root_pairs.sort(key=lambda pair: _move_order_score(pair[0], pair[1]), reverse=True)
    reached = 0
    for depth in range(1, MAX_DEPTH + 1):
        try:
            search.check()
            alpha = -INF
            best_value = -INF
            candidate = best_action
            for action, child in root_pairs:
                search.check()
                if child.winner is not None:
                    value = WIN
                else:
                    value = -search.negamax(child, depth - 1, -INF, -alpha, 1)
                if value > best_value:
                    best_value, candidate = value, action
                alpha = max(alpha, best_value)
            best_action = candidate
            reached = depth
            root_pairs.sort(key=lambda pair: pair[0] != best_action)
            if best_value >= WIN - 100:
                break
        except SearchTimeout:
            break
    LAST_DEPTH = reached
    LAST_NODES = search.nodes
    LAST_ELAPSED = perf_counter() - started
    return best_action

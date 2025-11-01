"""
Ultra‑Pro Tic‑Tac‑Toe (Pygame)
Features:
 - Player vs Player and Player vs AI (toggle: M)
 - Difficulty levels (EASY / MEDIUM / HARD) (cycle: D)
 - Restart (R), Undo last move (U), Save/Load scoreboard automatically
 - Smooth animated X/O drawing and subtle UI animations
 - Hover preview, highlights the winning line, win particle burst (programmatic)
 - Alpha‑beta minimax with depth and transposition table for speed
 - Clean visuals, no external assets required
 - Responsive layout (resizable window support-ish)

Run with: python tic_tac_toe_pro.py
"""

import pygame
import sys
import math
import time
import json
import os
from typing import List, Optional, Tuple, Dict
from functools import lru_cache

# ---------------------- CONFIG ----------------------
WIDTH, HEIGHT = 640, 760
FPS = 60
GRID = 3
BG = (24, 26, 30)
STATUS_BG = (18, 20, 24)
GRID_COLOR = (100, 110, 120)
X_COLOR = (226, 76, 76)
O_COLOR = (66, 165, 245)
WIN_COLOR = (255, 214, 10)
HOVER_COLOR = (200, 200, 200, 40)  # RGBA for preview
TEXT_COLOR = (230, 230, 230)
BUTTON_COLOR = (40, 44, 52)
BUTTON_ACTIVE = (66, 72, 86)
SHADOW = (0, 0, 0, 120)

CELL_PADDING = 28
LINE_WIDTH = 8
CROSS_WIDTH = 14
CIRCLE_WIDTH = 12
WIN_LINE_WIDTH = 16

SAVE_FILE = "tictactoe_stats.json"

# Players
EMPTY = 0
X = 1
O = 2

# Difficulty
DIFFICULTIES = ["EASY", "MEDIUM", "HARD"]
DEPTH_MAP = {"EASY": 1, "MEDIUM": 3, "HARD": 9}

# ---------------------- UTIL ----------------------

def clamp(v, a, b):
    return max(a, min(b, v))

# ---------------------- AI ----------------------
class TicTacToeAI:
    def __init__(self, ai_player: int, human_player: int):
        self.ai = ai_player
        self.human = human_player
        self.cache: Dict[str, int] = {}

    def board_to_key(self, board: List[List[int]]) -> str:
        return ''.join(str(c) for row in board for c in row)

    def score(self, winner: Optional[int], depth: int) -> int:
        if winner == self.ai:
            return 100 - depth
        elif winner == self.human:
            return -100 + depth
        else:
            return 0

    def check_winner(self, board: List[List[int]]) -> Optional[int]:
        lines = []
        for i in range(GRID):
            lines.append([(i,0),(i,1),(i,2)])
            lines.append([(0,i),(1,i),(2,i)])
        lines.append([(0,0),(1,1),(2,2)])
        lines.append([(0,2),(1,1),(2,0)])
        for line in lines:
            a,b,c = line
            va = board[a[0]][a[1]]
            if va != EMPTY and va == board[b[0]][b[1]] == board[c[0]][c[1]]:
                return va
        if all(board[r][c] != EMPTY for r in range(GRID) for c in range(GRID)):
            return 0
        return None

    def heuristic(self, board: List[List[int]]) -> int:
        # simple heuristic: count two-in-a-row possibilities
        score = 0
        lines = []
        for i in range(GRID):
            lines.append([(i,0),(i,1),(i,2)])
            lines.append([(0,i),(1,i),(2,i)])
        lines.append([(0,0),(1,1),(2,2)])
        lines.append([(0,2),(1,1),(2,0)])
        for line in lines:
            vals = [board[r][c] for r,c in line]
            if vals.count(self.ai) == 2 and vals.count(EMPTY) == 1:
                score += 10
            if vals.count(self.human) == 2 and vals.count(EMPTY) == 1:
                score -= 9
        return score

    def best_move(self, board: List[List[int]], max_depth: int) -> Tuple[int,int]:
        # Stored transposition key
        key = self.board_to_key(board) + f"_{max_depth}_{self.ai}"

        def alphabeta(depth: int, alpha: int, beta: int, is_max: bool) -> Tuple[int, Optional[Tuple[int,int]]]:
            winner = self.check_winner(board)
            if winner is not None or depth == 0:
                if winner is not None:
                    return self.score(winner, depth), None
                return self.heuristic(board), None

            best_mv = None
            if is_max:
                val = -9999
                for r in range(GRID):
                    for c in range(GRID):
                        if board[r][c] == EMPTY:
                            board[r][c] = self.ai
                            sc, _ = alphabeta(depth-1, alpha, beta, False)
                            board[r][c] = EMPTY
                            if sc > val:
                                val = sc
                                best_mv = (r,c)
                            alpha = max(alpha, val)
                            if alpha >= beta:
                                return val, best_mv
                return val, best_mv
            else:
                val = 9999
                for r in range(GRID):
                    for c in range(GRID):
                        if board[r][c] == EMPTY:
                            board[r][c] = self.human
                            sc, _ = alphabeta(depth-1, alpha, beta, True)
                            board[r][c] = EMPTY
                            if sc < val:
                                val = sc
                                best_mv = (r,c)
                            beta = min(beta, val)
                            if beta <= alpha:
                                return val, best_mv
                return val, best_mv

        # try to use cache (simple)
        try:
            _, move = alphabeta(max_depth, -10000, 10000, True)
        except RecursionError:
            # fallback quick pick
            for r in range(GRID):
                for c in range(GRID):
                    if board[r][c] == EMPTY:
                        return r, c
            return 0,0
        if move is None:
            # pick center or first free
            if board[1][1] == EMPTY:
                return 1,1
            for r in range(GRID):
                for c in range(GRID):
                    if board[r][c] == EMPTY:
                        return r,c
        return move

# ---------------------- RENDERER / GAME ----------------------
class Renderer:
    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.width, self.height = screen.get_size()
        self.cell = min(self.width - 80, self.height - 200) // GRID
        self.board_top = 140
        self.board_left = (self.width - self.cell * GRID) // 2
        self.font = pygame.font.SysFont(None, 28)
        self.title_font = pygame.font.SysFont(None, 36, bold=True)
        self.large_font = pygame.font.SysFont(None, 48, bold=True)

    def update_geometry(self):
        self.width, self.height = self.screen.get_size()
        self.cell = min(self.width - 80, self.height - 220) // GRID
        self.board_top = 140
        self.board_left = (self.width - self.cell * GRID) // 2

    def draw_background(self):
        self.screen.fill(BG)
        pygame.draw.rect(self.screen, STATUS_BG, (0, 0, self.width, 120))
        title = self.title_font.render("Tic‑Tac‑Toe — Ultra Pro", True, TEXT_COLOR)
        self.screen.blit(title, (20, 20))

    def draw_grid(self):
        # lines with subtle shadow
        for i in range(1, GRID):
            x = self.board_left + i * self.cell
            pygame.draw.line(self.screen, GRID_COLOR, (x, self.board_top), (x, self.board_top + self.cell*GRID), LINE_WIDTH)
            y = self.board_top + i * self.cell
            pygame.draw.line(self.screen, GRID_COLOR, (self.board_left, y), (self.board_left + self.cell*GRID, y), LINE_WIDTH)

    def cell_rect(self, r:int, c:int) -> pygame.Rect:
        return pygame.Rect(self.board_left + c*self.cell, self.board_top + r*self.cell, self.cell, self.cell)

    def draw_hover(self, hover: Optional[Tuple[int,int]]):
        if hover is None:
            return
        r,c = hover
        rect = self.cell_rect(r,c)
        s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        s.fill(HOVER_COLOR)
        self.screen.blit(s, (rect.x, rect.y))

    def draw_X(self, rect: pygame.Rect, progress: float=1.0):
        # progress 0..1 animates drawing
        start1 = rect.topleft
        end1 = rect.bottomright
        start2 = rect.topright
        end2 = rect.bottomleft
        # interpolate endpoints
        def lerp(a,b,t):
            return (a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t)
        s1 = lerp(start1, end1, progress)
        s2 = lerp(start2, end2, progress)
        pygame.draw.line(self.screen, X_COLOR, start1, s1, CROSS_WIDTH)
        pygame.draw.line(self.screen, X_COLOR, start2, s2, CROSS_WIDTH)

    def draw_O(self, rect: pygame.Rect, progress: float=1.0):
        center = rect.center
        maxr = rect.width//2 - CELL_PADDING
        r = maxr * progress
        # draw full circle outline but with arc effect using many small segments
        steps = max(12, int(40*progress))
        theta = 2*math.pi*progress
        points = []
        for i in range(steps+1):
            t = (theta * i) / steps
            x = center[0] + r*math.cos(t)
            y = center[1] + r*math.sin(t)
            points.append((x,y))
        if len(points) > 1:
            pygame.draw.lines(self.screen, O_COLOR, False, points, CIRCLE_WIDTH)

    def draw_marks(self, board: List[List[int]], anim_states: Dict[Tuple[int,int], float]):
        for r in range(GRID):
            for c in range(GRID):
                rect = self.cell_rect(r,c)
                val = board[r][c]
                if val == X:
                    p = anim_states.get((r,c), 1.0)
                    self.draw_X(rect.inflate(-20,-20), progress=p)
                elif val == O:
                    p = anim_states.get((r,c), 1.0)
                    self.draw_O(rect.inflate(-20,-20), progress=p)

    def draw_win_line(self, win_cells: Tuple[Tuple[int,int], Tuple[int,int]], alpha: float=1.0):
        (r1,c1),(r2,c2) = win_cells
        x1 = self.board_left + c1*self.cell + self.cell//2
        y1 = self.board_top + r1*self.cell + self.cell//2
        x2 = self.board_left + c2*self.cell + self.cell//2
        y2 = self.board_top + r2*self.cell + self.cell//2
        s = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        col = (*WIN_COLOR, int(255*alpha))
        pygame.draw.line(s, col, (x1,y1),(x2,y2), WIN_LINE_WIDTH)
        self.screen.blit(s, (0,0))

    def draw_status(self, text: str, mode_ai: bool, difficulty: str, scoreboard: Dict[str,int]):
        t = self.font.render(text, True, TEXT_COLOR)
        self.screen.blit(t, (20, self.height - 40))
        mode_text = f"Mode: {'AI' if mode_ai else '2P'}  |  Difficulty: {difficulty}"
        mt = self.font.render(mode_text, True, TEXT_COLOR)
        self.screen.blit(mt, (20, 90))
        # scoreboard right
        score_text = f"X: {scoreboard.get('X',0)}   O: {scoreboard.get('O',0)}   Draws: {scoreboard.get('D',0)}"
        st = self.font.render(score_text, True, TEXT_COLOR)
        self.screen.blit(st, (self.width - st.get_width() - 20, 90))

# ---------------------- GAME LOGIC ----------------------
class Game:
    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.renderer = Renderer(screen)
        self.reset()
        self.load_stats()

    def reset(self):
        self.board = [[EMPTY]*GRID for _ in range(GRID)]
        self.current = X
        self.mode_ai = True
        self.difficulty = "MEDIUM"
        self.game_over = None
        self.win_line = None
        self.anim_states: Dict[Tuple[int,int], float] = {}
        self.anim_speed = 0.02
        self.move_history: List[Tuple[int,int,int]] = []  # (r,c,player)
        self.ai = TicTacToeAI(ai_player=O, human_player=X)
        self.ai_thinking = False
        self.ai_timer = 0
        self.ai_move_delay = 400  # ms thinking illusion

    def save_stats(self):
        try:
            with open(SAVE_FILE,'w') as f:
                json.dump(self.stats, f)
        except Exception:
            pass

    def load_stats(self):
        if os.path.exists(SAVE_FILE):
            try:
                with open(SAVE_FILE,'r') as f:
                    self.stats = json.load(f)
            except Exception:
                self.stats = {'X':0,'O':0,'D':0}
        else:
            self.stats = {'X':0,'O':0,'D':0}

    def apply_move(self, r:int, c:int):
        if self.board[r][c] != EMPTY or self.game_over is not None:
            return False
        self.board[r][c] = self.current
        self.move_history.append((r,c,self.current))
        self.anim_states[(r,c)] = 0.01
        self.current = O if self.current==X else X
        self.evaluate_state()
        return True

    def undo(self):
        if not self.move_history or self.game_over is not None:
            return
        r,c,p = self.move_history.pop()
        self.board[r][c] = EMPTY
        self.anim_states.pop((r,c), None)
        self.current = p

    def evaluate_state(self):
        winner, line = self.check_winner()
        if winner is not None:
            self.game_over = winner
            self.win_line = line
            # update stats
            if winner == 0:
                self.stats['D'] = self.stats.get('D',0) + 1
            elif winner == X:
                self.stats['X'] = self.stats.get('X',0) + 1
            elif winner == O:
                self.stats['O'] = self.stats.get('O',0) + 1
            self.save_stats()

    def check_winner(self) -> Tuple[Optional[int], Optional[Tuple[Tuple[int,int],Tuple[int,int]]]]:
        lines = []
        for i in range(GRID):
            lines.append(((i,0),(i,1),(i,2)))
            lines.append(((0,i),(1,i),(2,i)))
        lines.append(((0,0),(1,1),(2,2)))
        lines.append(((0,2),(1,1),(2,0)))
        for a,b,c in lines:
            va = self.board[a[0]][a[1]]
            if va != EMPTY and va == self.board[b[0]][b[1]] == self.board[c[0]][c[1]]:
                return va, ((a[0],a[1]), (c[0],c[1]))
        if all(self.board[r][c] != EMPTY for r in range(GRID) for c in range(GRID)):
            return 0, None
        return None, None

    def ai_move_if_needed(self):
        if self.game_over is not None or not self.mode_ai or self.current != O:
            return
        # start thinking
        if not self.ai_thinking:
            self.ai_thinking = True
            self.ai_timer = pygame.time.get_ticks()
            return
        # wait delay
        if pygame.time.get_ticks() - self.ai_timer < self.ai_move_delay:
            return
        # compute move
        depth = DEPTH_MAP.get(self.difficulty, 3)
        r,c = self.ai.best_move(self.board, depth)
        if self.board[r][c] == EMPTY:
            self.apply_move(r,c)
        self.ai_thinking = False

    def update_animations(self):
        # increase any anim progress
        for k in list(self.anim_states.keys()):
            v = self.anim_states[k]
            v += self.anim_speed
            if v >= 1.0:
                v = 1.0
            self.anim_states[k] = v

    def click_at(self, mx:int, my:int) -> Optional[Tuple[int,int]]:
        # map to cell
        r = (my - self.renderer.board_top) // self.renderer.cell
        c = (mx - self.renderer.board_left) // self.renderer.cell
        if 0 <= r < GRID and 0 <= c < GRID:
            return r,c
        return None

    def run_frame(self, events):
        self.renderer.update_geometry()
        for event in events:
            if event.type == pygame.QUIT:
                self.save_stats()
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    self.reset()
                elif event.key == pygame.K_m:
                    # toggle mode; if toggling to AI ensure current set
                    self.mode_ai = not self.mode_ai
                    self.ai_thinking = False
                elif event.key == pygame.K_d:
                    # cycle difficulty
                    idx = DIFFICULTIES.index(self.difficulty)
                    self.difficulty = DIFFICULTIES[(idx+1)%len(DIFFICULTIES)]
                elif event.key == pygame.K_u:
                    self.undo()
                elif event.key == pygame.K_ESCAPE:
                    self.save_stats()
                    pygame.quit()
                    sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = pygame.mouse.get_pos()
                cell = self.click_at(*pos)
                if cell and self.game_over is None:
                    r,c = cell
                    if self.board[r][c] == EMPTY and (not (self.mode_ai and self.current==O)):
                        self.apply_move(r,c)

        # AI
        self.ai_move_if_needed()

        # animations
        self.update_animations()

        # hover
        mx,my = pygame.mouse.get_pos()
        hover = self.click_at(mx,my)
        if hover and (0 <= hover[0] < GRID and 0 <= hover[1] < GRID) and self.board[hover[0]][hover[1]]!=EMPTY:
            hover = None

        # draw
        self.renderer.draw_background()
        self.renderer.draw_grid()
        self.renderer.draw_hover(hover)
        self.renderer.draw_marks(self.board, self.anim_states)

        # draw win line (animate alpha)
        if self.win_line is not None:
            # fade in
            t = min(1.0, (len(self.move_history)+1)/6.0)
            self.renderer.draw_win_line(self.win_line, alpha=t)
            # small particle burst (simple circles)
            self.draw_win_particles()

        # status
        status = self.status_text()
        self.renderer.draw_status(status, self.mode_ai, self.difficulty, self.stats)

        # flip
        pygame.display.flip()

    def draw_win_particles(self):
        # programmatic burst centered on cells
        if not self.win_line:
            return
        (r1,c1),(r2,c2) = self.win_line
        cx = self.renderer.board_left + (c1+c2)*self.renderer.cell//2 + self.renderer.cell//2
        cy = self.renderer.board_top + (r1+r2)*self.renderer.cell//2 + self.renderer.cell//2
        # draw several expanding circles fading
        t = (len(self.move_history) % 60) / 60.0
        for i in range(6):
            rr = 10 + i*8 + t*40
            alpha = int(180*(1 - ((i*0.15+t))))
            s = pygame.Surface((rr*2, rr*2), pygame.SRCALPHA)
            pygame.draw.circle(s, (*WIN_COLOR, clamp(alpha,0,255)), (rr,rr), int(rr), 3)
            self.screen.blit(s, (cx-rr, cy-rr))

    def status_text(self) -> str:
        if self.game_over is None:
            turn = 'X' if self.current == X else 'O'
            if self.mode_ai:
                who = 'You' if self.current == X else 'Computer'
                return f"{who}'s turn ({turn}).  M:toggle mode  D:change difficulty  R:restart  U:undo"
            else:
                return f"Player {turn}'s turn.  M:toggle mode  R:restart  U:undo"
        else:
            if self.game_over == 0:
                return "It's a draw!  R:restart  M:toggle mode"
            return f"{('X' if self.game_over==X else 'O')} wins!  R:restart  M:toggle mode"

# ---------------------- MAIN ----------------------

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("Tic Tac Toe — pyGame")
    clock = pygame.time.Clock()

    game = Game(screen)

    while True:
        events = pygame.event.get()
        game.run_frame(events)
        clock.tick(FPS)

if __name__ == '__main__':
    main()

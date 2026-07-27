"""
Cat Game — A quiet monochrome cat collecting fish in procedural mazes.

Run with: python game.py              (play + record)
          python game.py --ai          (AI plays using trained model)
          python game.py --no-record   (play without recording)

Visual direction: warm paper, monochrome ink, ordered halftone dots.
"""

import math
import os
import random
import sys

import numpy as np
import pygame


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
GRID_W, GRID_H = 15, 15
CELL_SIZE = 40
WINDOW_W = GRID_W * CELL_SIZE
WINDOW_H = GRID_H * CELL_SIZE
CAPTURE_SIZE = 84
FPS = 10
NUM_FISH = 5
MOVE_COOLDOWN = 150

# Warm monochrome print palette. Avoid pure white and pure black so the game
# feels like ink printed on slightly aged paper.
COLOR_PAPER = (244, 241, 230)
COLOR_PAPER_DEEP = (232, 228, 214)
COLOR_INK = (39, 39, 35)
COLOR_INK_MID = (103, 101, 92)
COLOR_INK_FAINT = (184, 180, 166)
COLOR_INK_GHOST = (218, 214, 201)
COLOR_PANEL = (248, 245, 235)

BAYER_4X4 = (
    (0, 8, 2, 10),
    (12, 4, 14, 6),
    (3, 11, 1, 9),
    (15, 7, 13, 5),
)

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_NAMES = ["up", "down", "left", "right"]
NUM_ACTIONS = 4

_FONT_CACHE = {}


# ---------------------------------------------------------------------------
# MAZE GENERATOR
# ---------------------------------------------------------------------------
def generate_maze(w, h):
    """Return a GRID_W x GRID_H grid where True is a passage."""
    maze = [[False] * (2 * w + 1) for _ in range(2 * h + 1)]

    def carve(cx, cy):
        maze[2 * cy + 1][2 * cx + 1] = True
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        random.shuffle(directions)

        for dx, dy in directions:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not maze[2 * ny + 1][2 * nx + 1]:
                maze[2 * cy + 1 + dy][2 * cx + 1 + dx] = True
                carve(nx, ny)

    carve(0, 0)

    grid = [[False] * GRID_W for _ in range(GRID_H)]
    maze_height = len(maze)
    maze_width = len(maze[0])

    for y in range(GRID_H):
        for x in range(GRID_W):
            maze_y = int(y * maze_height / GRID_H)
            maze_x = int(x * maze_width / GRID_W)
            grid[y][x] = maze[maze_y][maze_x]

    for x in range(GRID_W):
        grid[0][x] = False
        grid[GRID_H - 1][x] = False

    for y in range(GRID_H):
        grid[y][0] = False
        grid[y][GRID_W - 1] = False

    grid[1][1] = True
    grid[1][2] = True
    grid[2][1] = True
    return grid


def find_open_cells(grid):
    return [
        (x, y)
        for y in range(GRID_H)
        for x in range(GRID_W)
        if grid[y][x]
    ]


# ---------------------------------------------------------------------------
# GAME STATE
# ---------------------------------------------------------------------------
class CatGame:
    def __init__(self):
        self.level = 0
        self.score = 0
        self.total_fish = 0
        self.mode_label = "PLAY"
        self._background_surface = None
        self.new_level()

    def new_level(self):
        self.level += 1
        maze_width = max(3, GRID_W // 2)
        maze_height = max(3, GRID_H // 2)
        self.grid = generate_maze(maze_width, maze_height)

        open_cells = find_open_cells(self.grid)
        if len(open_cells) < NUM_FISH + 3:
            for y in range(1, GRID_H - 1):
                for x in range(1, GRID_W - 1):
                    if random.random() > 0.3:
                        self.grid[y][x] = True
            open_cells = find_open_cells(self.grid)

        random.shuffle(open_cells)
        self.cat_x, self.cat_y = open_cells[0]

        open_cells.sort(
            key=lambda cell: abs(cell[0] - self.cat_x) + abs(cell[1] - self.cat_y),
            reverse=True,
        )
        self.exit_x, self.exit_y = open_cells[0]

        fish_candidates = [
            cell
            for cell in open_cells
            if cell != (self.cat_x, self.cat_y)
            and cell != (self.exit_x, self.exit_y)
        ]
        random.shuffle(fish_candidates)
        self.fish = fish_candidates[:NUM_FISH]
        self.fish_remaining = len(self.fish)
        self.exit_open = False
        self._background_surface = None

    def move_cat(self, action):
        dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][action]
        next_x, next_y = self.cat_x + dx, self.cat_y + dy

        if next_x < 0 or next_x >= GRID_W or next_y < 0 or next_y >= GRID_H:
            return "wall"
        if not self.grid[next_y][next_x]:
            return "wall"

        self.cat_x, self.cat_y = next_x, next_y

        if (next_x, next_y) in self.fish:
            self.fish.remove((next_x, next_y))
            self.fish_remaining -= 1
            self.score += 10
            self.total_fish += 1
            if self.fish_remaining == 0:
                self.exit_open = True
            return "fish"

        if next_x == self.exit_x and next_y == self.exit_y and self.exit_open:
            self.score += 50
            self.new_level()
            return "exit"

        return "move"


# ---------------------------------------------------------------------------
# HALFTONE HELPERS
# ---------------------------------------------------------------------------
def get_font(size, bold=False):
    key = (size, bold)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = pygame.font.SysFont(
            ["ibmplexmono", "couriernew", "monospace"], size, bold=bold
        )
    return _FONT_CACHE[key]


def draw_ordered_dots(
    surface,
    rect,
    tone,
    *,
    color=COLOR_INK,
    spacing=5,
    radius=1,
    phase=(0, 0),
):
    """Draw a stable Bayer ordered-dot pattern inside a rectangle."""
    if tone <= 0:
        return

    threshold = max(0.0, min(1.0, tone)) * 16
    offset_x, offset_y = phase
    start_x = rect.left + ((offset_x - rect.left) % spacing)
    start_y = rect.top + ((offset_y - rect.top) % spacing)

    for y in range(start_y, rect.bottom, spacing):
        for x in range(start_x, rect.right, spacing):
            matrix_x = (x // spacing) % 4
            matrix_y = (y // spacing) % 4
            if BAYER_4X4[matrix_y][matrix_x] < threshold:
                pygame.draw.circle(surface, color, (x, y), radius)


def point_in_ellipse(px, py, rect):
    radius_x = rect.width / 2
    radius_y = rect.height / 2
    if radius_x == 0 or radius_y == 0:
        return False

    center_x = rect.left + radius_x
    center_y = rect.top + radius_y
    return (
        ((px - center_x) ** 2) / (radius_x ** 2)
        + ((py - center_y) ** 2) / (radius_y ** 2)
        <= 1
    )


def draw_ellipse_dots(surface, rect, tone, color=COLOR_INK_MID, spacing=4):
    threshold = max(0.0, min(1.0, tone)) * 16
    for y in range(rect.top, rect.bottom, spacing):
        for x in range(rect.left, rect.right, spacing):
            matrix_x = (x // spacing) % 4
            matrix_y = (y // spacing) % 4
            if (
                point_in_ellipse(x, y, rect)
                and BAYER_4X4[matrix_y][matrix_x] < threshold
            ):
                pygame.draw.circle(surface, color, (x, y), 1)


def draw_dotted_line(surface, color, start, end, spacing=6, radius=1):
    start_x, start_y = start
    end_x, end_y = end
    distance = math.hypot(end_x - start_x, end_y - start_y)
    if distance == 0:
        return

    steps = max(1, int(distance / spacing))
    for step in range(steps + 1):
        progress = step / steps
        x = round(start_x + (end_x - start_x) * progress)
        y = round(start_y + (end_y - start_y) * progress)
        pygame.draw.circle(surface, color, (x, y), radius)


def build_level_background(game):
    background = pygame.Surface((WINDOW_W, WINDOW_H))
    background.fill(COLOR_PAPER)

    texture_rect = pygame.Rect(0, WINDOW_H // 2, WINDOW_W, WINDOW_H // 2)
    draw_ordered_dots(
        background,
        texture_rect,
        0.16,
        color=COLOR_INK_GHOST,
        spacing=7,
        radius=1,
        phase=(1, 2),
    )

    for y in range(GRID_H):
        for x in range(GRID_W):
            if game.grid[y][x]:
                continue

            cell_rect = pygame.Rect(
                x * CELL_SIZE,
                y * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE,
            )
            pygame.draw.rect(background, COLOR_PAPER_DEEP, cell_rect)

            vertical_weight = 0.38 + (y / max(1, GRID_H - 1)) * 0.18
            draw_ordered_dots(
                background,
                cell_rect,
                vertical_weight,
                color=COLOR_INK_MID,
                spacing=5,
                radius=1,
                phase=(x % 3, y % 3),
            )

            left_open = x > 0 and game.grid[y][x - 1]
            right_open = x < GRID_W - 1 and game.grid[y][x + 1]
            top_open = y > 0 and game.grid[y - 1][x]
            bottom_open = y < GRID_H - 1 and game.grid[y + 1][x]

            if left_open:
                draw_dotted_line(background, COLOR_INK, cell_rect.topleft, cell_rect.bottomleft, spacing=4)
            if right_open:
                draw_dotted_line(background, COLOR_INK, cell_rect.topright, cell_rect.bottomright, spacing=4)
            if top_open:
                draw_dotted_line(background, COLOR_INK, cell_rect.topleft, cell_rect.topright, spacing=4)
            if bottom_open:
                draw_dotted_line(background, COLOR_INK, cell_rect.bottomleft, cell_rect.bottomright, spacing=4)

    pygame.draw.rect(background, COLOR_INK, background.get_rect(), 2)
    return background


def draw_exit(surface, game, frame_count):
    origin_x = game.exit_x * CELL_SIZE
    origin_y = game.exit_y * CELL_SIZE
    center_x = origin_x + CELL_SIZE // 2
    base_y = origin_y + CELL_SIZE - 7

    outer_rect = pygame.Rect(origin_x + 7, origin_y + 5, CELL_SIZE - 14, CELL_SIZE - 11)
    inner_rect = outer_rect.inflate(-9, -8)

    if game.exit_open:
        pulse = 0.30 + 0.18 * (1 + math.sin(frame_count * 0.22)) / 2
        draw_ordered_dots(
            surface,
            outer_rect.inflate(14, 14),
            pulse,
            color=COLOR_INK_FAINT,
            spacing=4,
            radius=1,
            phase=(frame_count // 4, 0),
        )
        outline_color = COLOR_INK
        interior_color = COLOR_PAPER
    else:
        outline_color = COLOR_INK_MID
        interior_color = COLOR_PAPER_DEEP

    pygame.draw.line(surface, outline_color, (outer_rect.left, outer_rect.centery), (outer_rect.left, base_y), 2)
    pygame.draw.line(surface, outline_color, (outer_rect.right, outer_rect.centery), (outer_rect.right, base_y), 2)
    pygame.draw.arc(
        surface,
        outline_color,
        pygame.Rect(outer_rect.left, outer_rect.top, outer_rect.width, outer_rect.width),
        0,
        math.pi,
        2,
    )
    pygame.draw.line(surface, outline_color, (outer_rect.left - 2, base_y), (outer_rect.right + 2, base_y), 2)

    pygame.draw.rect(
        surface,
        interior_color,
        pygame.Rect(inner_rect.left, inner_rect.centery - 1, inner_rect.width, base_y - inner_rect.centery),
    )
    pygame.draw.arc(
        surface,
        interior_color,
        pygame.Rect(inner_rect.left, inner_rect.top, inner_rect.width, inner_rect.width),
        0,
        math.pi,
        max(5, inner_rect.width // 2),
    )

    if game.exit_open:
        pygame.draw.circle(surface, COLOR_INK, (center_x, base_y - 11), 2)
        pygame.draw.line(surface, COLOR_INK, (center_x, base_y - 9), (center_x, base_y - 6), 1)
    else:
        lock_x, lock_y = center_x, base_y - 11
        pygame.draw.arc(surface, COLOR_INK_MID, pygame.Rect(lock_x - 4, lock_y - 6, 8, 8), 0, math.pi, 1)
        pygame.draw.rect(surface, COLOR_INK_MID, (lock_x - 4, lock_y - 2, 8, 7), 1)


def draw_fish(surface, fish_x, fish_y, index, frame_count):
    center_x = fish_x * CELL_SIZE + CELL_SIZE // 2
    center_y = fish_y * CELL_SIZE + CELL_SIZE // 2
    center_y += round(math.sin(frame_count * 0.16 + index * 1.7))

    body_rect = pygame.Rect(center_x - 8, center_y - 5, 16, 10)
    pygame.draw.ellipse(surface, COLOR_PANEL, body_rect)
    pygame.draw.ellipse(surface, COLOR_INK, body_rect, 2)
    draw_ellipse_dots(surface, body_rect.inflate(-4, -3), 0.35, COLOR_INK_MID, 4)

    tail = [
        (body_rect.left + 1, center_y),
        (body_rect.left - 7, center_y - 6),
        (body_rect.left - 7, center_y + 6),
    ]
    pygame.draw.polygon(surface, COLOR_PANEL, tail)
    pygame.draw.lines(surface, COLOR_INK, True, tail, 2)
    pygame.draw.circle(surface, COLOR_INK, (body_rect.right - 4, center_y - 1), 1)


def draw_cat(surface, game, frame_count):
    origin_x = game.cat_x * CELL_SIZE
    origin_y = game.cat_y * CELL_SIZE
    bob = 1 if (frame_count // 8) % 2 else 0

    body_rect = pygame.Rect(origin_x + 9, origin_y + 19 + bob, 23, 15)
    head_center = (origin_x + 21, origin_y + 16 + bob)
    head_radius = 10

    tail_shift = round(math.sin(frame_count * 0.12) * 2)
    tail_rect = pygame.Rect(origin_x + 25, origin_y + 21 + tail_shift, 14, 13)
    pygame.draw.arc(surface, COLOR_INK, tail_rect, -1.3, 1.5, 2)

    pygame.draw.ellipse(surface, COLOR_PANEL, body_rect)
    pygame.draw.ellipse(surface, COLOR_INK, body_rect, 2)
    draw_ellipse_dots(surface, body_rect.inflate(-3, -3), 0.42, COLOR_INK_MID, 4)

    pygame.draw.circle(surface, COLOR_PANEL, head_center, head_radius)
    pygame.draw.circle(surface, COLOR_INK, head_center, head_radius, 2)

    left_ear = [
        (head_center[0] - 8, head_center[1] - 5),
        (head_center[0] - 7, head_center[1] - 15),
        (head_center[0] - 1, head_center[1] - 8),
    ]
    right_ear = [
        (head_center[0] + 2, head_center[1] - 8),
        (head_center[0] + 8, head_center[1] - 15),
        (head_center[0] + 9, head_center[1] - 5),
    ]

    pygame.draw.polygon(surface, COLOR_PANEL, left_ear)
    pygame.draw.lines(surface, COLOR_INK, True, left_ear, 2)
    pygame.draw.polygon(surface, COLOR_PANEL, right_ear)
    pygame.draw.lines(surface, COLOR_INK, True, right_ear, 2)

    draw_ordered_dots(
        surface,
        pygame.Rect(head_center[0] - 7, head_center[1] - 5, 8, 9),
        0.4,
        color=COLOR_INK_MID,
        spacing=3,
        radius=1,
    )

    eye_y = head_center[1] - 1
    pygame.draw.circle(surface, COLOR_INK, (head_center[0] - 4, eye_y), 1)
    pygame.draw.circle(surface, COLOR_INK, (head_center[0] + 4, eye_y), 1)
    pygame.draw.circle(surface, COLOR_INK, (head_center[0], eye_y + 4), 1)
    pygame.draw.line(surface, COLOR_INK_MID, (head_center[0], eye_y + 5), (head_center[0] - 3, eye_y + 7), 1)
    pygame.draw.line(surface, COLOR_INK_MID, (head_center[0], eye_y + 5), (head_center[0] + 3, eye_y + 7), 1)


def draw_hud(surface, game):
    panel_height = 38
    panel = pygame.Surface((WINDOW_W, panel_height), pygame.SRCALPHA)
    panel.fill((*COLOR_PANEL, 246))
    surface.blit(panel, (0, 0))

    pygame.draw.line(surface, COLOR_INK, (0, panel_height - 1), (WINDOW_W, panel_height - 1), 1)
    draw_dotted_line(surface, COLOR_INK_FAINT, (0, panel_height - 5), (WINDOW_W, panel_height - 5), spacing=7)

    small_font = get_font(12, bold=True)
    value_font = get_font(14, bold=True)

    label = small_font.render(f"CAT STUDY // {game.mode_label}", True, COLOR_INK_MID)
    surface.blit(label, (10, 6))

    level = value_font.render(f"LEVEL {game.level:02d}", True, COLOR_INK)
    surface.blit(level, (10, 20))

    score = value_font.render(f"SCORE {game.score:04d}", True, COLOR_INK)
    surface.blit(score, (WINDOW_W // 2 - score.get_width() // 2, 12))

    fish_label = value_font.render(f"FISH {game.total_fish:03d}", True, COLOR_INK)
    surface.blit(fish_label, (WINDOW_W - fish_label.get_width() - 10, 12))


def draw_status(surface, game):
    status_font = get_font(13, bold=True)
    message = f"COLLECT {game.fish_remaining} MORE" if game.fish_remaining > 0 else "THE DOOR IS OPEN"
    rendered = status_font.render(message, True, COLOR_INK)

    width = rendered.get_width() + 26 + NUM_FISH * 11
    height = 28
    x = WINDOW_W // 2 - width // 2
    y = WINDOW_H - height - 9
    rect = pygame.Rect(x, y, width, height)

    pygame.draw.rect(surface, COLOR_PANEL, rect, border_radius=14)
    pygame.draw.rect(surface, COLOR_INK, rect, 1, border_radius=14)
    surface.blit(rendered, (x + 12, y + 7))

    pip_start = x + rendered.get_width() + 21
    collected_this_level = NUM_FISH - game.fish_remaining
    for index in range(NUM_FISH):
        pip_x = pip_start + index * 11
        pip_y = y + height // 2
        if index < collected_this_level:
            pygame.draw.circle(surface, COLOR_INK, (pip_x, pip_y), 3)
        else:
            pygame.draw.circle(surface, COLOR_INK_MID, (pip_x, pip_y), 3, 1)


def draw_game(surface, game, frame_count):
    if game._background_surface is None:
        game._background_surface = build_level_background(game)

    surface.blit(game._background_surface, (0, 0))
    draw_exit(surface, game, frame_count)

    for index, (fish_x, fish_y) in enumerate(game.fish):
        draw_fish(surface, fish_x, fish_y, index, frame_count)

    draw_cat(surface, game, frame_count)
    draw_hud(surface, game)
    draw_status(surface, game)


def capture_frame(surface):
    frame = pygame.surfarray.array3d(surface)
    frame = np.transpose(frame, (1, 0, 2))

    height, width = frame.shape[:2]
    indices_y = np.linspace(0, height - 1, CAPTURE_SIZE, dtype=int)
    indices_x = np.linspace(0, width - 1, CAPTURE_SIZE, dtype=int)
    return frame[np.ix_(indices_y, indices_x)]


# ---------------------------------------------------------------------------
# RECORDING
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.frames_dir = os.path.join(data_dir, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)

        existing = [name for name in os.listdir(self.frames_dir) if name.endswith(".npy")]
        self.frame_count = len(existing)

        self.actions_file = os.path.join(data_dir, "actions.csv")
        if not os.path.exists(self.actions_file):
            with open(self.actions_file, "w", encoding="utf-8") as file:
                file.write("frame_id,action\n")

        print(f"Recorder ready. {self.frame_count} existing frames found.")

    def record(self, frame, action):
        frame_id = f"frame_{self.frame_count:06d}"
        np.save(os.path.join(self.frames_dir, f"{frame_id}.npy"), frame)
        with open(self.actions_file, "a", encoding="utf-8") as file:
            file.write(f"{frame_id},{action}\n")
        self.frame_count += 1


# ---------------------------------------------------------------------------
# AI PLAYER
# ---------------------------------------------------------------------------
class AIPlayer:
    def __init__(self, model_path="cat_brain.pt"):
        try:
            import torch
            from model import CatCNN

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = CatCNN(num_actions=NUM_ACTIONS).to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            self.torch = torch
            print(f"AI model loaded from {model_path}")
        except FileNotFoundError:
            print(f"ERROR: Model file '{model_path}' not found.")
            print("Train a model first: python train.py")
            sys.exit(1)
        except ImportError:
            print("ERROR: PyTorch not installed. Run: pip install torch")
            sys.exit(1)

    def predict(self, frame):
        frame_tensor = self.torch.FloatTensor(frame).permute(2, 0, 1) / 255.0
        frame_tensor = frame_tensor.unsqueeze(0).to(self.device)

        with self.torch.no_grad():
            logits = self.model(frame_tensor)
            return logits.argmax(dim=1).item()


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def main():
    ai_mode = "--ai" in sys.argv
    no_record = "--no-record" in sys.argv
    recording = not ai_mode and not no_record

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Cat Study — Collect the Fish")
    clock = pygame.time.Clock()

    game = CatGame()
    if ai_mode:
        game.mode_label = "AI"
    elif recording:
        game.mode_label = "RECORDING"
    else:
        game.mode_label = "PLAY"

    frame_count = 0
    recorder = Recorder() if recording else None
    ai_player = AIPlayer() if ai_mode else None

    if recording:
        print("\n  RECORDING MODE — Your moves are being saved.")
        print("  Arrow keys or WASD to move. ESC to stop.\n")
    elif ai_mode:
        print("\n  AI MODE — Watching the trained model play.\n")
    else:
        print("\n  PLAY MODE — No recording. Just quiet cat research.\n")

    last_move_time = 0
    running = True

    while running:
        current_time = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        action = None

        if ai_mode:
            frame = capture_frame(screen)
            action = ai_player.predict(frame)
            pygame.time.wait(200)
        elif current_time - last_move_time >= MOVE_COOLDOWN:
            keys = pygame.key.get_pressed()
            if keys[pygame.K_UP] or keys[pygame.K_w]:
                action = ACTION_UP
            elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                action = ACTION_DOWN
            elif keys[pygame.K_LEFT] or keys[pygame.K_a]:
                action = ACTION_LEFT
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                action = ACTION_RIGHT

        if action is not None:
            if recording:
                frame = capture_frame(screen)

            result = game.move_cat(action)
            last_move_time = current_time

            if recording and result != "wall":
                recorder.record(frame, action)

        draw_game(screen, game, frame_count)
        pygame.display.flip()
        frame_count += 1
        clock.tick(FPS)

    pygame.quit()
    if recorder:
        print(f"\nDone! Recorded {recorder.frame_count} frames total.")
        print(f"Data saved in: {recorder.data_dir}/")
        print("\nNext step: python train.py")


if __name__ == "__main__":
    main()

"""
Cat Game — A chill little cat collecting fish in procedural mazes.
Run with: python game.py              (play + record)
          python game.py --ai          (AI plays using trained model)
          python game.py --no-record   (play without recording)
"""

import pygame
import numpy as np
import random
import sys
import os
import time
from collections import deque

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
GRID_W, GRID_H = 15, 15          # maze size in cells
CELL_SIZE = 40                     # pixels per cell
WINDOW_W = GRID_W * CELL_SIZE     # 600px
WINDOW_H = GRID_H * CELL_SIZE     # 600px
CAPTURE_SIZE = 84                  # downscaled frame size for model input
FPS = 10                           # game speed (10 = nice for recording)
NUM_FISH = 5                       # fish per level
MOVE_COOLDOWN = 150                # ms between moves (prevents key repeat spam)

# COLORS (pastel / cute palette)
COLOR_BG        = (45, 42, 56)      # dark purple-gray floor
COLOR_WALL      = (72, 68, 90)      # slightly lighter walls
COLOR_CAT       = (255, 183, 77)    # warm orange cat
COLOR_CAT_EAR   = (230, 155, 50)    # darker ear
COLOR_CAT_EYE   = (50, 40, 60)      # dark eyes
COLOR_FISH      = (129, 212, 250)   # light blue fish
COLOR_FISH_ALT  = (100, 230, 180)   # teal fish variant
COLOR_EXIT      = (178, 255, 140)   # soft green exit
COLOR_EXIT_GLOW = (140, 220, 100)   # exit border glow
COLOR_SCORE_BG  = (35, 32, 46)      # HUD background
COLOR_TEXT       = (220, 215, 230)   # HUD text

# ACTIONS
ACTION_UP    = 0
ACTION_DOWN  = 1
ACTION_LEFT  = 2
ACTION_RIGHT = 3
ACTION_NAMES = ["up", "down", "left", "right"]
NUM_ACTIONS  = 4

# ---------------------------------------------------------------------------
# MAZE GENERATOR  (recursive backtracking)
# ---------------------------------------------------------------------------
def generate_maze(w, h):
    """Returns a 2D grid: True = passage, False = wall."""
    # Start with everything as walls
    maze = [[False] * (2 * w + 1) for _ in range(2 * h + 1)]
    
    def carve(cx, cy):
        maze[2 * cy + 1][2 * cx + 1] = True
        dirs = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        random.shuffle(dirs)
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not maze[2 * ny + 1][2 * nx + 1]:
                maze[2 * cy + 1 + dy][2 * cx + 1 + dx] = True
                carve(nx, ny)
    
    carve(0, 0)
    
    # Map to GRID_W x GRID_H grid
    # We'll use a simpler approach: scale the maze to fit our grid
    grid = [[False] * GRID_W for _ in range(GRID_H)]
    mh = len(maze)
    mw = len(maze[0])
    for y in range(GRID_H):
        for x in range(GRID_W):
            my = int(y * mh / GRID_H)
            mx = int(x * mw / GRID_W)
            grid[y][x] = maze[my][mx]
    
    # Ensure borders are walls
    for x in range(GRID_W):
        grid[0][x] = False
        grid[GRID_H - 1][x] = False
    for y in range(GRID_H):
        grid[y][0] = False
        grid[y][GRID_W - 1] = False
    
    # Ensure start area is open
    grid[1][1] = True
    grid[1][2] = True
    grid[2][1] = True
    
    return grid


def find_open_cells(grid):
    """Return list of (x, y) that are passages."""
    cells = []
    for y in range(GRID_H):
        for x in range(GRID_W):
            if grid[y][x]:
                cells.append((x, y))
    return cells


# ---------------------------------------------------------------------------
# GAME STATE
# ---------------------------------------------------------------------------
class CatGame:
    def __init__(self):
        self.level = 0
        self.score = 0
        self.total_fish = 0
        self.new_level()
    
    def new_level(self):
        """Generate a fresh maze with fish and an exit."""
        self.level += 1
        
        # Generate maze
        maze_w = max(3, GRID_W // 2)
        maze_h = max(3, GRID_H // 2)
        self.grid = generate_maze(maze_w, maze_h)
        
        open_cells = find_open_cells(self.grid)
        if len(open_cells) < NUM_FISH + 3:
            # Fallback: open more cells
            for y in range(1, GRID_H - 1):
                for x in range(1, GRID_W - 1):
                    if random.random() > 0.3:
                        self.grid[y][x] = True
            open_cells = find_open_cells(self.grid)
        
        random.shuffle(open_cells)
        
        # Place cat at first open cell
        self.cat_x, self.cat_y = open_cells[0]
        
        # Place exit far from cat
        open_cells.sort(key=lambda c: abs(c[0] - self.cat_x) + abs(c[1] - self.cat_y), reverse=True)
        self.exit_x, self.exit_y = open_cells[0]
        
        # Place fish in remaining cells (not on cat or exit)
        fish_candidates = [c for c in open_cells if c != (self.cat_x, self.cat_y) and c != (self.exit_x, self.exit_y)]
        random.shuffle(fish_candidates)
        self.fish = fish_candidates[:NUM_FISH]
        
        # Exit is locked until all fish collected
        self.fish_remaining = len(self.fish)
        self.exit_open = False
    
    def move_cat(self, action):
        """Move the cat. Returns: 'fish', 'exit', 'wall', or 'move'."""
        dx, dy = [(0, -1), (0, 1), (-1, 0), (1, 0)][action]
        nx, ny = self.cat_x + dx, self.cat_y + dy
        
        # Check bounds and walls
        if nx < 0 or nx >= GRID_W or ny < 0 or ny >= GRID_H:
            return "wall"
        if not self.grid[ny][nx]:
            return "wall"
        
        self.cat_x, self.cat_y = nx, ny
        
        # Check fish pickup
        if (nx, ny) in self.fish:
            self.fish.remove((nx, ny))
            self.fish_remaining -= 1
            self.score += 10
            self.total_fish += 1
            if self.fish_remaining == 0:
                self.exit_open = True
            return "fish"
        
        # Check exit
        if nx == self.exit_x and ny == self.exit_y and self.exit_open:
            self.score += 50
            self.new_level()
            return "exit"
        
        return "move"


# ---------------------------------------------------------------------------
# RENDERING
# ---------------------------------------------------------------------------
def draw_game(surface, game, frame_count):
    """Draw the game state to a surface."""
    surface.fill(COLOR_BG)
    
    # Draw walls
    for y in range(GRID_H):
        for x in range(GRID_W):
            if not game.grid[y][x]:
                rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(surface, COLOR_WALL, rect)
                # Subtle inner shadow
                pygame.draw.rect(surface, (60, 56, 78), rect, 1)
    
    # Draw exit
    ex, ey = game.exit_x * CELL_SIZE, game.exit_y * CELL_SIZE
    if game.exit_open:
        # Pulsing glow effect
        pulse = abs((frame_count % 40) - 20) / 20.0
        glow_size = int(4 + pulse * 4)
        glow_rect = pygame.Rect(ex - glow_size, ey - glow_size, 
                                CELL_SIZE + glow_size * 2, CELL_SIZE + glow_size * 2)
        s = pygame.Surface((glow_rect.w, glow_rect.h), pygame.SRCALPHA)
        pygame.draw.rect(s, (*COLOR_EXIT_GLOW, 60), s.get_rect(), border_radius=8)
        surface.blit(s, glow_rect)
        pygame.draw.rect(surface, COLOR_EXIT, (ex + 4, ey + 4, CELL_SIZE - 8, CELL_SIZE - 8), border_radius=6)
    else:
        # Locked exit — dimmer
        pygame.draw.rect(surface, (80, 80, 70), (ex + 4, ey + 4, CELL_SIZE - 8, CELL_SIZE - 8), border_radius=6)
        pygame.draw.rect(surface, (100, 100, 85), (ex + 4, ey + 4, CELL_SIZE - 8, CELL_SIZE - 8), 2, border_radius=6)
    
    # Draw fish
    for i, (fx, fy) in enumerate(game.fish):
        cx = fx * CELL_SIZE + CELL_SIZE // 2
        cy = fy * CELL_SIZE + CELL_SIZE // 2
        color = COLOR_FISH if i % 2 == 0 else COLOR_FISH_ALT
        # Diamond shape
        bob = int(2 * np.sin(frame_count * 0.15 + i))
        size = CELL_SIZE // 4
        points = [
            (cx, cy - size + bob),      # top
            (cx + size, cy + bob),      # right
            (cx, cy + size + bob),      # bottom
            (cx - size, cy + bob),      # left
        ]
        pygame.draw.polygon(surface, color, points)
        # Small shine
        pygame.draw.circle(surface, (255, 255, 255), (cx - 2, cy - size + 3 + bob), 2)
    
    # Draw cat
    cx = game.cat_x * CELL_SIZE
    cy = game.cat_y * CELL_SIZE
    pad = 6
    
    # Body
    pygame.draw.rect(surface, COLOR_CAT, 
                     (cx + pad, cy + pad + 4, CELL_SIZE - pad * 2, CELL_SIZE - pad * 2 - 2),
                     border_radius=6)
    
    # Ears (triangles)
    ear_w = 7
    ear_h = 8
    # Left ear
    pygame.draw.polygon(surface, COLOR_CAT_EAR, [
        (cx + pad + 3, cy + pad + 4),
        (cx + pad + 3 + ear_w, cy + pad + 4),
        (cx + pad + 3 + ear_w // 2, cy + pad + 4 - ear_h),
    ])
    # Right ear
    pygame.draw.polygon(surface, COLOR_CAT_EAR, [
        (cx + CELL_SIZE - pad - 3 - ear_w, cy + pad + 4),
        (cx + CELL_SIZE - pad - 3, cy + pad + 4),
        (cx + CELL_SIZE - pad - 3 - ear_w // 2, cy + pad + 4 - ear_h),
    ])
    
    # Eyes
    eye_y = cy + pad + 12
    pygame.draw.circle(surface, COLOR_CAT_EYE, (cx + pad + 9, eye_y), 3)
    pygame.draw.circle(surface, COLOR_CAT_EYE, (cx + CELL_SIZE - pad - 9, eye_y), 3)
    # Eye shine
    pygame.draw.circle(surface, (255, 255, 255), (cx + pad + 8, eye_y - 1), 1)
    pygame.draw.circle(surface, (255, 255, 255), (cx + CELL_SIZE - pad - 10, eye_y - 1), 1)
    
    # Draw HUD bar at bottom (or top)
    hud_h = 32
    hud_y = WINDOW_H  # Below the game
    # We'll draw it on top of the game area instead
    hud_rect = pygame.Rect(0, 0, WINDOW_W, hud_h)
    s = pygame.Surface((WINDOW_W, hud_h), pygame.SRCALPHA)
    s.fill((*COLOR_SCORE_BG, 200))
    surface.blit(s, (0, 0))
    
    font = pygame.font.SysFont("monospace", 16, bold=True)
    
    fish_text = font.render(f"Fish: {game.total_fish}", True, COLOR_FISH)
    surface.blit(fish_text, (10, 7))
    
    score_text = font.render(f"Score: {game.score}", True, COLOR_TEXT)
    surface.blit(score_text, (WINDOW_W // 2 - score_text.get_width() // 2, 7))
    
    level_text = font.render(f"Lvl {game.level}", True, COLOR_EXIT)
    surface.blit(level_text, (WINDOW_W - level_text.get_width() - 10, 7))
    
    # Fish remaining indicator
    if game.fish_remaining > 0:
        rem_text = font.render(f"{game.fish_remaining} fish left", True, COLOR_FISH)
    else:
        rem_text = font.render("Find the exit!", True, COLOR_EXIT)
    surface.blit(rem_text, (WINDOW_W // 2 - rem_text.get_width() // 2, WINDOW_H - 24))


def capture_frame(surface):
    """Capture the game surface as an 84x84 numpy array."""
    # Get pixel data
    frame = pygame.surfarray.array3d(surface)  # (W, H, 3)
    frame = np.transpose(frame, (1, 0, 2))     # (H, W, 3)
    
    # Downscale to 84x84 using simple nearest-neighbor
    h, w = frame.shape[:2]
    indices_y = np.linspace(0, h - 1, CAPTURE_SIZE, dtype=int)
    indices_x = np.linspace(0, w - 1, CAPTURE_SIZE, dtype=int)
    frame_small = frame[np.ix_(indices_y, indices_x)]
    
    return frame_small


# ---------------------------------------------------------------------------
# RECORDING
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.frames_dir = os.path.join(data_dir, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        
        # Count existing frames to continue numbering
        existing = [f for f in os.listdir(self.frames_dir) if f.endswith(".npy")]
        self.frame_count = len(existing)
        
        self.actions_file = os.path.join(data_dir, "actions.csv")
        if not os.path.exists(self.actions_file):
            with open(self.actions_file, "w") as f:
                f.write("frame_id,action\n")
        
        print(f"Recorder ready. {self.frame_count} existing frames found.")
    
    def record(self, frame, action):
        """Save a frame-action pair."""
        frame_id = f"frame_{self.frame_count:06d}"
        np.save(os.path.join(self.frames_dir, f"{frame_id}.npy"), frame)
        with open(self.actions_file, "a") as f:
            f.write(f"{frame_id},{action}\n")
        self.frame_count += 1


# ---------------------------------------------------------------------------
# AI PLAYER (loads trained model)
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
        """Given an 84x84x3 frame, return an action (0-3)."""
        # Normalize and reshape for model
        frame_tensor = self.torch.FloatTensor(frame).permute(2, 0, 1) / 255.0  # (3, 84, 84)
        frame_tensor = frame_tensor.unsqueeze(0).to(self.device)  # (1, 3, 84, 84)
        
        with self.torch.no_grad():
            logits = self.model(frame_tensor)
            action = logits.argmax(dim=1).item()
        
        return action


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def main():
    # Parse args
    ai_mode = "--ai" in sys.argv
    no_record = "--no-record" in sys.argv
    recording = not ai_mode and not no_record
    
    # Init pygame
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Cat Game — Collecting Fish!")
    clock = pygame.time.Clock()
    
    # Init game
    game = CatGame()
    frame_count = 0
    
    # Init recorder or AI
    recorder = Recorder() if recording else None
    ai_player = AIPlayer() if ai_mode else None
    
    if recording:
        print("\n  RECORDING MODE — Play the game! Your moves are being saved.")
        print("  Arrow keys to move. Close window or press ESC to stop.\n")
    elif ai_mode:
        print("\n  AI MODE — Watching the trained model play.\n")
    else:
        print("\n  PLAY MODE — No recording. Just vibes.\n")
    
    last_move_time = 0
    running = True
    
    while running:
        current_time = pygame.time.get_ticks()
        
        # --- Events ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        # --- Input ---
        action = None
        
        if ai_mode:
            # AI decides
            frame = capture_frame(screen)
            action = ai_player.predict(frame)
            # Slow down so it's watchable
            pygame.time.wait(200)
        
        else:
            # Human plays with held-key movement
            if current_time - last_move_time >= MOVE_COOLDOWN:
                keys = pygame.key.get_pressed()
                if keys[pygame.K_UP] or keys[pygame.K_w]:
                    action = ACTION_UP
                elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
                    action = ACTION_DOWN
                elif keys[pygame.K_LEFT] or keys[pygame.K_a]:
                    action = ACTION_LEFT
                elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                    action = ACTION_RIGHT
        
        # --- Update ---
        if action is not None:
            # Capture frame BEFORE the move (model sees state, picks action)
            if recording:
                frame = capture_frame(screen)
            
            result = game.move_cat(action)
            last_move_time = current_time
            
            # Record the frame-action pair
            if recording and result != "wall":
                recorder.record(frame, action)
        
        # --- Draw ---
        draw_game(screen, game, frame_count)
        pygame.display.flip()
        frame_count += 1
        clock.tick(FPS)
    
    # Cleanup
    pygame.quit()
    if recorder:
        print(f"\nDone! Recorded {recorder.frame_count} frames total.")
        print(f"Data saved in: {recorder.data_dir}/")
        print(f"\nNext step: python train.py")


if __name__ == "__main__":
    main()

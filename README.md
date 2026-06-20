# Cat Game - AI Lo-Fi Stream Project

A little orange cat collecting fish in procedural mazes.
You play it, it learns from you, then it plays forever on stream.

## Setup

```bash
pip install pygame torch numpy
```

## Step 1: Play and record

```bash
python game.py
```

Arrow keys (or WASD) to move the cat. Collect all the fish,
then walk to the green exit. The game records every move you make.

Play for **30+ minutes** to get enough training data.
Press ESC or close the window when done.

## Step 2: Train the model

```bash
python train.py
```

Takes a few minutes on a laptop. Saves `cat_brain.pt`.

For more training: `python train.py --epochs 20`

## Step 3: Watch the AI play

```bash
python game.py --ai
```

## Step 4: Improve it (DAgger)

If the AI gets stuck in certain spots:

1. Play those tricky areas yourself: `python game.py`
2. Retrain: `python train.py`
3. Check again: `python game.py --ai`

Each round makes it smarter.

## Files

```
game.py      — The game (play + record + AI mode)
model.py     — Tiny CNN (3 conv layers, ~50k params)
train.py     — Training script
data/        — Your recorded frames + actions (created when you play)
cat_brain.pt — Trained model (created when you train)
```

## Controls

| Key         | Action |
|-------------|--------|
| Arrow keys  | Move   |
| WASD        | Move   |
| ESC         | Quit   |

## Flags

| Flag          | What it does                |
|---------------|---------------------------  |
| `--ai`        | AI plays using trained model|
| `--no-record` | Play without recording      |

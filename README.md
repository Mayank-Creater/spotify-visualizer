# Spotify Visualizer

A PyQt6-based audio visualizer for Linux. It shows a circular disc with the current song's album art and colourful visualizer bars arranged radially around it, on a transparent background.

## Motto behind building it
Nothing. No one asked for it. But just I thought I can (same reason as the Lyrics project). So, here it is.

## Requirements

- Python 3
- PyQt6
- numpy
- PulseAudio tools: `pactl`, `parec`
- `playerctl` (for song info / album art)

Install Python deps:

```bash
python -m venv venv
```

```bash
pip install -r requirements.txt
```

## Run

```bash
python visualize_gui.py
```

## Controls

- Click & drag anywhere to move the frameless window
- Press `Esc` to close
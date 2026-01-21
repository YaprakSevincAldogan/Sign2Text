# Documentation Assets

This folder contains images and GIFs for README.md

## Required Screenshots/GIFs:

1. **demo.gif** - Real-time recognition demo showing hand gestures being recognized
2. **collection.png** - Screenshot of the data collection window (collect_imgs.py)
3. **inference.png** - Screenshot of inference window showing prediction and hand landmarks

## How to capture:

### For demo.gif:
- Use screen recording tool (e.g., QuickTime, OBS)
- Run `python src/inference.py`
- Show different hand gestures being recognized
- Convert video to GIF using: https://ezgif.com/video-to-gif

### For collection.png:
- Run `python src/collect_imgs.py`
- Take screenshot when the instruction text is visible

### For inference.png:
- Run `python src/inference.py`
- Make a gesture
- Take screenshot when prediction box and landmarks are visible

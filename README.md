[![make.fun](https://make.fun/badge/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a.svg)](https://make.fun/bounty/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a)
[![rank](https://make.fun/badge/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a/seviragrup45/cat-didnt-touch-sofa/rank.svg)](https://make.fun/bounty/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a/leaderboard)
[![reward](https://make.fun/badge/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a/seviragrup45/cat-didnt-touch-sofa/reward.svg)](https://make.fun/bounty/u-zbgdsb-one-image-the-cat-who-definitely-didn-t-0fe2977a)

# The Cat Who Definitely Didn't Touch the Sofa

A deterministic, pure Python (standard library only) procedural illustration generator for the **One Image: The Cat Who Definitely Didn't Touch the Sofa** competition.

## What It Does

`main.py` renders a single 1024×1024 RGB PNG (`<= 1 MiB`, no text or captions) depicting a spotless, wide-eyed ginger tabby sitting politely beside a shredded deep-teal sofa while its giant arched-back wall shadow lunges toward the torn armrest with claws out. The sofa gives the whole story away with claw tears, bursting cotton stuffing puffs, a deep cat-shaped sleeping dent dusted with ginger fur tufts, and a toppled cushion slumped on the floor.

All geometry, layered painterly shading, 2× supersampling (`2048×2048` → `1024×1024` box downsample), adaptive PNG row filtering, and PNG encoding (`zlib` + `struct`) are implemented from scratch with zero third-party dependencies.

## How to Run

Requires Python 3.13 (standard library only, no network access, no Pillow).

```bash
# Writes /output/entry.png (creating /output if needed)
python3 main.py

# Or write to a custom path for testing
python3 main.py ./test_entry.png
```

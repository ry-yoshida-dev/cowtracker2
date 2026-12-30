# cowtracker2.graphs

## Overview

> **Noncommercial research use only.** This code and the released weights are under the [FAIR Noncommercial Research License](https://github.com/ry-yoshida-dev/cowtracker2/blob/main/LICENSE), which forbids using them, or any output or result of them, in connection with commercial uses, and requires passing them on under the same terms. Parts are under the [DINOv3 License](https://github.com/ry-yoshida-dev/cowtracker2/blob/main/cowtracker2/graphs/dinov3/LICENSE.md) as well; [NOTICE](https://github.com/ry-yoshida-dev/cowtracker2/blob/main/cowtracker2/graphs/NOTICE) lists the origins.

Typed PyTorch modules for running CoWTracker2, which tracks points queried on any frame of a video and tells whether each one moves in the world or only in the image. The modules load the released checkpoint, export to ONNX with `torch.onnx.export(dynamo=True)`, and give the tracks of upstream's `track_points`. The rest of the `cowtracker2` package is upstream code, unchanged.

| Module | Inputs | Outputs | Dynamic axes |
|---|---|---|---|
| `CowTracker2ClipEncoder` | `frames` (S, 3, 384, 640), RGB in [0, 1] | `clip_features` (S, 2816, 24, 40) | S ≥ 2 |
| `CowTracker2FeatureDecoder` | `clip_features`; `frames` | `feature_maps` (S, 64, 192, 320) | S |
| `CowTracker2TrackHead` | `feature_maps`; `query_points` (N, 2) `[x, y]` on the first frame | `points` (S, N, 2); `visibility`, `confidence`, `motion` (S, N), probabilities | S ≥ 2, N |

The frame size is fixed. Coordinates are pixels of the 384x640 input whose whole numbers are the centers of pixels, so scaling to and from a frame of another size needs `FrameScaling`. The encoder sees all frames of a clip at once; the decoder takes each frame on its own, in batches of any size; the maps of a clip serve any number of calls of the head.

## Installation

```bash
uv pip install cowtracker2 --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

The weights are `cowtracker2.safetensors` (3.9 GB) of [facebook/cowtracker2](https://huggingface.co/facebook/cowtracker2).

## Usage

```python
from pathlib import Path

import numpy as np
import torch

from cowtracker2.graphs import CowTracker2Graphs, DecisionRule, FrameScaling, VideoTracker

graphs = CowTracker2Graphs.from_checkpoint(Path("cowtracker2.safetensors")).to(torch.device("cuda"))
video = np.zeros((24, 720, 1280, 3), dtype=np.uint8)  # RGB frames
query_frames = torch.tensor([0, 10])
query_points = np.array([[600.0, 300.0], [100.0, 50.0]])  # [x, y] on these frames

scaling = FrameScaling(video.shape[1:3])
tracks = VideoTracker(graphs).track(
    scaling.resize(video).cuda(), query_frames, torch.from_numpy(scaling.to_input(query_points))
)
points = scaling.to_frame(tracks.points.cpu().double().numpy())  # (24, 2, 2)
is_visible = DecisionRule().is_visible(tracks)  # (24, 2)
is_moving = DecisionRule().is_moving(tracks)  # moved in the world since the query frame
```

`VideoTracker` adds the support points without which few points are tracked worse, runs both directions, and cuts clips of more than 125 frames into windows; `VideoTrackerSettings` changes each of these. It takes any `ClipModels`, so exported modules in another runtime are tracked by the same code.

Matrix products and convolutions run in `bfloat16` by default, everything else in `float32`, which is what upstream's `bfloat16` autocast does on a GPU, with half the memory for weights (about 2 GB). `MatrixPrecision.FLOAT32` runs all of it in `float32`; its weights stay mapped to the file.

Measured on a CPU in `float32`, besides the mapped weights, the network takes 2.1 GB for a clip of 2 frames, 3.9 GB for 4 and 7.4 GB for 8. Most of it is the feature decoder, whose batches of at most `CowTracker2Graphs.decoder_batch_size` frames (8, as upstream) bound it: 16 frames take 7.2 GB. Smaller batches give the same tracks.

## Components

| Component | Responsibility |
|---|---|
| [model_set.py](model_set.py) | `CowTracker2Graphs`: the modules of a checkpoint (`from_checkpoint`), run by PyTorch |
| [clip_encoder.py](clip_encoder.py) | `CowTracker2ClipEncoder`: frames of a clip to clip features |
| [feature_decoder.py](feature_decoder.py) | `CowTracker2FeatureDecoder`: clip features to feature maps |
| [track_head.py](track_head.py) | `CowTracker2TrackHead`: feature maps and queried points to tracks |
| [config.py](config.py) | `CowTracker2Config`: architecture |
| [weights.py](weights.py) | `CowTracker2Weights`: reading of the checkpoint |
| [matrix_precision.py](matrix_precision.py) | `MatrixPrecision`: type of the matrix products |
| [float32_layer_norm.py](float32_layer_norm.py) | `Float32LayerNorm`: normalization that keeps `float32` |
| [video_tracking/](video_tracking/README.md) | Tracking of a whole video with the modules |
| [clip_encoding/](clip_encoding/README.md) | Parts of the clip encoder |
| [feature_decoding/](feature_decoding/README.md) | Parts of the feature decoder |
| [point_refinement/](point_refinement/README.md) | Parts of the track head |
| [dinov3/](dinov3/README.md) | Transformer layers of DINOv3, under its license |
| [NOTICE](NOTICE) | Origins and licenses of the rewritten code |

## Development

```bash
uv sync --extra dev
uv run pytest               # add --run-slow to compare the released weights with upstream
uv run ruff check && uv run mypy && uv run basedpyright   # new code only
```

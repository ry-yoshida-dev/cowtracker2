# tests

## Overview

Tests of the code this fork adds (`cowtracker2.graphs`). The test marked `slow` takes the released weights from the Hugging Face cache, downloading them if needed, and runs only with `--run-slow`.

## Components

| Component | Responsibility |
|---|---|
| [test_equivalence.py](test_equivalence.py) | Tracks equal to upstream's, on small random weights |
| [test_released_weights.py](test_released_weights.py) | Tracks equal to upstream's, on the released weights |
| [test_onnx_export.py](test_onnx_export.py) | ONNX Runtime equal to PyTorch for any number of frames and points |
| [test_weights.py](test_weights.py) | Reading of the checkpoint, its errors and the types of the weights |
| [test_video_tracking.py](test_video_tracking.py) | Support points, windows, scaling and thresholds equal to upstream's |
| [onnx_export.py](onnx_export.py) | Export as InferenceEngine's `OnnxExporter` does and comparison with ONNX Runtime |
| [hub.py](hub.py) | Download of the released weights |
| [conftest.py](conftest.py) | `--run-slow` option and seeding |
| [upstream/](upstream/README.md) | Upstream's model as the reference |

"""The released weights against upstream's ``track_points``, in ``float32``, one model in memory at a time.

Queries on the middle of three frames are tracked in both directions on clips of two frames, which takes 6 GB.
"""

import gc

import numpy as np
import numpy.typing as npt
import pytest
import torch

from cowtracker2.graphs import CowTracker2Graphs, FrameScaling, MatrixPrecision, VideoTracker
from cowtracker2.predictor import track_points
from tests.hub import download_checkpoint
from tests.upstream import released_model

FRAME_SIZE = (120, 200)
QUERIES = np.array([[1, 60.0, 50.0], [1, 77.0, 61.5], [1, 150.25, 30.0]])


def moving_square() -> npt.NDArray[np.uint8]:
    frames = np.random.default_rng(0).integers(0, 80, (1, *FRAME_SIZE, 3), dtype=np.uint8).repeat(3, axis=0)
    for index, frame in enumerate(frames):
        frame[40:70, 50 + 6 * index : 80 + 6 * index] = 230
    return frames


@pytest.mark.slow
def test_tracks_match_upstream() -> None:
    path = download_checkpoint()
    expected: dict[str, npt.NDArray[np.float32]] = track_points(
        released_model(path), moving_square(), QUERIES, device="cpu"
    )
    gc.collect()

    scaling = FrameScaling(FRAME_SIZE)
    tracks = VideoTracker(CowTracker2Graphs.from_checkpoint(path, MatrixPrecision.FLOAT32)).track(
        scaling.resize(moving_square()),
        torch.from_numpy(QUERIES[:, 0]).long(),
        torch.from_numpy(scaling.to_input(QUERIES[:, 1:])),
    )

    for name, actual, tolerance in (
        ("tracks", scaling.to_frame(tracks.points.double().numpy()), 1e-2),
        ("vis", tracks.visibility.numpy(), 1e-3),
        ("conf", tracks.confidence.numpy(), 1e-3),
        ("motion", tracks.motion.numpy(), 1e-3),
    ):
        print(f"{name}: max abs diff {np.abs(actual - expected[name]).max():.2e}")
        np.testing.assert_allclose(actual, expected[name], atol=tolerance, rtol=0)

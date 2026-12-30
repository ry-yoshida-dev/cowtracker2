"""The modules and the video tracker against upstream's model, on small random weights."""

from pathlib import Path

import pytest
import torch

from cowtracker2.graphs import (
    ClipTracks,
    CowTracker2Graphs,
    MatrixPrecision,
    VideoTracker,
    VideoTrackerSettings,
    WindowPlan,
)
from cowtracker2.predictor import track_queries
from tests.upstream import SMALL_CONFIG, SmallUpstream, compute_layer_norm_in_float32, small_checkpoint


@pytest.fixture(scope="module")
def upstream() -> SmallUpstream:
    torch.manual_seed(1)
    return SmallUpstream()


@pytest.fixture(scope="module")
def checkpoint(upstream: SmallUpstream, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return small_checkpoint(upstream, tmp_path_factory.mktemp("weights"))


def random_points(count: int) -> torch.Tensor:
    height, width = SMALL_CONFIG.input_size
    return torch.rand(count, 2) * torch.tensor([width - 1.0, height - 1.0])


def assert_tracks_match(tracks: ClipTracks, expected: dict[str, torch.Tensor], tolerance: float) -> None:
    for name, actual in (
        ("track", tracks.points),
        ("vis", tracks.visibility),
        ("conf", tracks.confidence),
        ("motion", tracks.motion),
    ):
        difference = (actual - expected[name]).abs().nan_to_num().max()
        print(f"{name}: max abs diff {difference:.2e}")
        torch.testing.assert_close(actual, expected[name], atol=tolerance, rtol=0, equal_nan=True)


@pytest.mark.parametrize("precision", list(MatrixPrecision))
def test_clip_matches_upstream(
    upstream: SmallUpstream, checkpoint: Path, precision: MatrixPrecision, monkeypatch: pytest.MonkeyPatch
) -> None:
    compute_layer_norm_in_float32(monkeypatch)
    monkeypatch.setattr(upstream, "autocast_dtype", precision.dtype)
    graphs = CowTracker2Graphs.from_checkpoint(checkpoint, precision, SMALL_CONFIG)
    frames, points = torch.rand(10, 3, *SMALL_CONFIG.input_size), random_points(7)

    expected = upstream.clip_forward(frames[None], points[None])
    tracks = graphs.track_points(graphs.encode_clip(frames), points)

    assert (expected["track"][0, 1:] - points).abs().max() > 1
    assert_tracks_match(tracks, {name: values[0] for name, values in expected.items()}, tolerance=1e-3)


@pytest.mark.parametrize("is_bidirectional", [True, False])
@pytest.mark.parametrize("max_point_frames", [None, 1000])
def test_video_matches_upstream(
    upstream: SmallUpstream, checkpoint: Path, is_bidirectional: bool, max_point_frames: int | None
) -> None:
    graphs = CowTracker2Graphs.from_checkpoint(checkpoint, MatrixPrecision.FLOAT32, SMALL_CONFIG)
    video = torch.randint(0, 256, (5, 3, *SMALL_CONFIG.input_size), dtype=torch.uint8)
    query_frames, points = torch.tensor([0, 4, 2, 0, 2, 0]), random_points(6)

    expected = track_queries(
        upstream,
        video.float(),
        query_frames,
        points,
        bidirectional=is_bidirectional,
        max_point_frames=max_point_frames,
    )
    settings = VideoTrackerSettings(max_point_frames=max_point_frames)
    tracks = VideoTracker(graphs, settings).track(video, query_frames, points, is_bidirectional)

    assert_tracks_match(tracks, expected, tolerance=1e-4)


@pytest.mark.parametrize("stride", [5, 3])
def test_windows_match_upstream(
    upstream: SmallUpstream, checkpoint: Path, stride: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in (("window_len", 5), ("window_stride", stride), ("window_memory", 3)):
        monkeypatch.setattr(upstream, name, value)
    graphs = CowTracker2Graphs.from_checkpoint(checkpoint, MatrixPrecision.FLOAT32, SMALL_CONFIG)
    video = torch.randint(0, 256, (13, 3, *SMALL_CONFIG.input_size), dtype=torch.uint8)
    query_frames, points = torch.tensor([0, 1]), random_points(2)

    expected = track_queries(upstream, video.float(), query_frames, points, support=False)
    settings = VideoTrackerSettings(
        support_lattice=None, window_plan=WindowPlan(length=5, stride=stride, max_memory_frames=3)
    )
    tracks = VideoTracker(graphs, settings).track(video, query_frames, points)

    assert_tracks_match(tracks, expected, tolerance=1e-4)

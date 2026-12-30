import numpy as np
import pytest
import torch

from cowtracker2.graphs import (
    ClipTracks,
    DecisionRule,
    FrameScaling,
    SupportLattice,
    VideoTracker,
    VideoTrackerSettings,
    WindowPlan,
)
from cowtracker2.heads.windowed import compute_windows, window_frames
from cowtracker2.predictor import MOTION_THRESHOLD, VIS_THRESHOLD, to_model_xy, to_native_xy, video_tensor
from cowtracker2.support import shared_lattice


class StillClipModels:
    """Leaves every point where it is queried and records the calls."""

    def __init__(self) -> None:
        self.num_encoded_frames: list[int] = []
        self.num_tracked_points: list[int] = []

    def encode_clip(self, frames: torch.Tensor) -> torch.Tensor:
        self.num_encoded_frames.append(len(frames))
        return frames

    def track_points(self, feature_maps: torch.Tensor, query_points: torch.Tensor) -> ClipTracks:
        self.num_tracked_points.append(len(query_points))
        values = torch.ones(len(feature_maps), len(query_points))
        return ClipTracks(
            points=query_points.expand(len(feature_maps), -1, -1), visibility=values, confidence=values, motion=values
        )


@pytest.mark.parametrize("input_size", [(384, 640), (64, 96)])
def test_support_points_match_upstream(input_size: tuple[int, int]) -> None:
    height, width = input_size
    points = torch.rand(20, 2) * torch.tensor([width - 1.0, height - 1.0])
    # Nodes at exactly the radius, and points at the border and outside.
    points = torch.cat([points, torch.tensor([[(width - 1) / 2 + 28, (height - 1) / 2], [0, 0], [-40.0, 5.0]])])
    assert torch.equal(SupportLattice().nodes(points, input_size), shared_lattice(points, height, width))


@pytest.mark.parametrize(("length", "stride"), [(125, 125), (125, 100), (12, 5), (2, 1)])
@pytest.mark.parametrize("num_frames", [2, 12, 125, 126, 251, 400])
def test_windows_match_upstream(length: int, stride: int, num_frames: int) -> None:
    windows = list(WindowPlan(length=length, stride=stride).windows(num_frames))
    expected = compute_windows(num_frames, length, stride)
    assert [(window.first_frame, window.end_frame) for window in windows] == expected
    assert [window.frames for window in windows] == [
        window_frames(index, start, end, 10) for index, (start, end) in enumerate(expected)
    ]
    assert [frame for window in windows for frame in window.new_frames] == list(range(num_frames))


def test_scaling_matches_upstream() -> None:
    video = np.random.default_rng(0).integers(0, 256, (2, 211, 317, 3), dtype=np.uint8)
    points = np.random.default_rng(1).uniform(0, 200, (5, 2))
    scaling = FrameScaling((211, 317))
    assert torch.equal(scaling.resize(video).float(), video_tensor(video, "cpu"))
    assert np.array_equal(scaling.to_input(points), to_model_xy(points, (317, 211), (640, 384)))
    assert np.array_equal(scaling.to_frame(points), to_native_xy(points, (317, 211), (640, 384)))


def test_scaling_refuses_frames_of_another_size() -> None:
    with pytest.raises(ValueError, match="must have shape"):
        FrameScaling((10, 20)).resize(np.zeros((2, 20, 10, 3), dtype=np.uint8))


def test_thresholds_match_upstream() -> None:
    rule = DecisionRule()
    assert (rule.visibility_threshold, rule.motion_threshold) == (VIS_THRESHOLD, MOTION_THRESHOLD)
    values = torch.tensor([[0.49, 0.5, 0.59, 0.61]])
    tracks = ClipTracks(points=torch.zeros(1, 4, 2), visibility=values, confidence=values, motion=values)
    assert rule.is_visible(tracks).tolist() == [[False, False, False, True]]
    assert rule.is_moving(tracks).tolist() == [[False, True, True, True]]


def test_groups_share_the_encoded_clip() -> None:
    models = StillClipModels()
    settings = VideoTrackerSettings(support_lattice=None, max_point_frames=12)
    video = torch.zeros(4, 3, 8, 8, dtype=torch.uint8)
    points = torch.rand(10, 2)
    tracks = VideoTracker(models, settings).track(video, torch.zeros(10, dtype=torch.int64), points)
    assert models.num_encoded_frames == [4]
    assert max(models.num_tracked_points) <= 3
    assert torch.equal(tracks.points, points.expand(4, -1, -1))


def test_forward_only_leaves_earlier_frames_untracked() -> None:
    video = torch.zeros(4, 3, 8, 8, dtype=torch.uint8)
    tracks = VideoTracker(StillClipModels()).track(
        video, torch.tensor([2, 3]), torch.ones(2, 2), is_bidirectional=False
    )
    assert tracks.points.isnan().all(dim=2).tolist() == [[True, True], [True, True], [False, True], [False, True]]
    assert tracks.visibility.tolist() == [[0, 0], [0, 0], [1, 0], [1, 0]]


@pytest.mark.parametrize(
    ("num_frames", "query_frames", "message"),
    [(1, [0], "2 or more"), (3, [3], "query_frames"), (3, [-1], "query_frames"), (3, [0, 1], "as many points")],
)
def test_reports_impossible_queries(num_frames: int, query_frames: list[int], message: str) -> None:
    video = torch.zeros(num_frames, 3, 8, 8, dtype=torch.uint8)
    with pytest.raises(ValueError, match=message):
        VideoTracker(StillClipModels()).track(video, torch.tensor(query_frames), torch.zeros(1, 2))

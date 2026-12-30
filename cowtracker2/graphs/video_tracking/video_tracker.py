from dataclasses import dataclass, field

import torch

from cowtracker2.graphs.video_tracking.clip_models import ClipModels
from cowtracker2.graphs.video_tracking.clip_tracks import ClipTracks
from cowtracker2.graphs.video_tracking.settings import VideoTrackerSettings


@dataclass(frozen=True, eq=False)
class VideoTracker:
    """
    Tracks points queried on any frames of a video, as upstream's ``track_points`` does.

    The points of each query frame are tracked together, forward through the frames after it and backward through those
    before it. Upstream encodes a clip again for every group of points; here all groups share the feature maps.

    Parameters
    ----------
    models : ClipModels
        The network.
    settings : VideoTrackerSettings
        Support points, windows and grouping.
    """

    models: ClipModels
    settings: VideoTrackerSettings = field(default_factory=VideoTrackerSettings)

    @torch.inference_mode()
    def track(
        self,
        frames: torch.Tensor,
        query_frames: torch.Tensor,
        query_points: torch.Tensor,
        is_bidirectional: bool = True,
    ) -> ClipTracks:
        """
        Track points.

        Parameters
        ----------
        frames : torch.Tensor
            RGB video at the input size, ``uint8``, shape ``(T, 3, H, W)`` with at least 2 frames; its device is that of
            the result.
        query_frames : torch.Tensor
            Frame each point is queried on, ``int64``, shape ``(N,)``.
        query_points : torch.Tensor
            ``[x, y]`` of each point in pixels of the input size, whole numbers being the centers of pixels, shape
            ``(N, 2)``.
        is_bidirectional : bool
            Whether the frames before each query frame are tracked too.

        Returns
        -------
        ClipTracks
            Tracks of the points on every frame. A point is not tracked on the frames before its query frame unless
            ``is_bidirectional``, and then not at all when its query frame is the last one.

        Raises
        ------
        ValueError
            If the video is not ``uint8`` or has fewer than 2 frames, the numbers of query frames and points differ, or
            a query frame lies outside of the video.
        """
        num_frames: int = frames.shape[0]
        if frames.dtype != torch.uint8 or frames.ndim != 4 or num_frames < 2:
            raise ValueError(f"frames must be 2 or more uint8 frames, got {frames.dtype} {tuple(frames.shape)}.")
        if query_points.shape != (len(query_frames), 2):
            raise ValueError(f"{len(query_frames)} query frames need as many points, got {tuple(query_points.shape)}.")
        if len(query_frames) and not 0 <= int(query_frames.min()) <= int(query_frames.max()) < num_frames:
            raise ValueError(f"query_frames must be in [0, {num_frames}).")
        query_frames = query_frames.to(frames.device)
        query_points = query_points.to(frames.device, torch.float32)
        tracks: ClipTracks = ClipTracks.untracked(num_frames, len(query_frames), frames.device)
        for query_frame in sorted({int(index) for index in query_frames.cpu()}):
            point_indices: torch.Tensor = (query_frames == query_frame).nonzero()[:, 0]
            # Forward last, so that it gives the tracks on the query frame.
            if is_bidirectional and query_frame > 0:
                backward: torch.Tensor = torch.arange(query_frame, -1, -1, device=frames.device)
                self._track_clip(frames, backward, query_points, point_indices, tracks)
            if query_frame < num_frames - 1:
                forward: torch.Tensor = torch.arange(query_frame, num_frames, device=frames.device)
                self._track_clip(frames, forward, query_points, point_indices, tracks)
        return tracks

    def _track_clip(
        self,
        frames: torch.Tensor,
        frame_indices: torch.Tensor,
        query_points: torch.Tensor,
        point_indices: torch.Tensor,
        tracks: ClipTracks,
    ) -> None:
        input_size: tuple[int, int] = (frames.shape[2], frames.shape[3])
        groups: list[tuple[torch.Tensor, torch.Tensor]] = [
            (group, self._with_support(query_points[group], input_size))
            for group in self._groups(point_indices, query_points, len(frame_indices), input_size)
        ]
        for window in self.settings.window_plan.windows(len(frame_indices)):
            feature_maps: torch.Tensor = self.models.encode_clip(frames[frame_indices[window.frames]].float() / 255.0)
            for group, points in groups:
                tracks.write(
                    self.models.track_points(feature_maps, points), frame_indices[list(window.new_frames)], group
                )

    def _with_support(self, points: torch.Tensor, input_size: tuple[int, int]) -> torch.Tensor:
        if self.settings.support_lattice is None:
            return points
        return torch.cat([points, self.settings.support_lattice.nodes(points, input_size)])

    def _groups(
        self, point_indices: torch.Tensor, query_points: torch.Tensor, num_frames: int, input_size: tuple[int, int]
    ) -> list[torch.Tensor]:
        """Halve all groups until the largest one, with its support points, fits ``max_point_frames``."""
        groups: list[torch.Tensor] = [point_indices]
        if self.settings.max_point_frames is None:
            return groups
        max_points: int = self.settings.max_point_frames // self.settings.window_plan.frames_per_pass(num_frames)
        while (
            max(len(group) for group in groups) > 1
            and max(len(self._with_support(query_points[group], input_size)) for group in groups) > max_points
        ):
            groups = [half for group in groups for half in group.tensor_split(2) if len(half)]
        return groups

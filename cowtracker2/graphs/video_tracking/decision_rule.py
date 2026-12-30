from dataclasses import dataclass

import torch

from cowtracker2.graphs.video_tracking.clip_tracks import ClipTracks


@dataclass(frozen=True, kw_only=True)
class DecisionRule:
    """
    Upstream rule that turns probabilities into flags.

    Parameters
    ----------
    visibility_threshold : float
        A point is visible when its visibility is at least this.
    motion_threshold : float
        A point is moving when its motion probability is at least this.
    """

    visibility_threshold: float = 0.6
    motion_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not (0 <= self.visibility_threshold <= 1 and 0 <= self.motion_threshold <= 1):
            raise ValueError(f"Thresholds must be in [0, 1], got {self}.")

    def is_visible(self, tracks: ClipTracks) -> torch.Tensor:
        """
        Decide which points are visible.

        Parameters
        ----------
        tracks : ClipTracks
            Tracks of ``N`` points on ``T`` frames.

        Returns
        -------
        torch.Tensor
            Boolean flags, shape ``(T, N)``.
        """
        return tracks.visibility >= self.visibility_threshold

    def is_moving(self, tracks: ClipTracks) -> torch.Tensor:
        """
        Decide which points have moved in the world since their query frame, not only in the image.

        Parameters
        ----------
        tracks : ClipTracks
            Tracks of ``N`` points on ``T`` frames.

        Returns
        -------
        torch.Tensor
            Boolean flags, shape ``(T, N)``.
        """
        return tracks.motion >= self.motion_threshold

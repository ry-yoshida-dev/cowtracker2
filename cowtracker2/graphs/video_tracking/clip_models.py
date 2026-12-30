from typing import Protocol

import torch

from cowtracker2.graphs.video_tracking.clip_tracks import ClipTracks


class ClipModels(Protocol):
    """
    The network as a video tracker calls it, whatever runs its modules: PyTorch, or an export in another runtime.

    :class:`~cowtracker2.graphs.CowTracker2Graphs` runs them with PyTorch.
    """

    def encode_clip(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Turn the frames of a clip into feature maps.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 1]`` at the input size, shape ``(S, 3, H, W)`` with at least 2 frames, the query frame
            first.

        Returns
        -------
        torch.Tensor
            Feature maps, which only :meth:`track_points` reads.
        """
        ...

    def track_points(self, feature_maps: torch.Tensor, query_points: torch.Tensor) -> ClipTracks:
        """
        Track points of the first frame through a clip.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps of the clip.
        query_points : torch.Tensor
            ``[x, y]`` on its first frame, in pixels of the input size, shape ``(N, 2)``.

        Returns
        -------
        ClipTracks
            Tracks of the points, on any device.
        """
        ...

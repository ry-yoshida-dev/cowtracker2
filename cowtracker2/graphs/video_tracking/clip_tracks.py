from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False, kw_only=True)
class ClipTracks:
    """
    Tracks of points through consecutive frames.

    Parameters
    ----------
    points : torch.Tensor
        ``[x, y]`` in pixels of the input size, shape ``(T, N, 2)``; NaN on frames a point was not tracked on.
    visibility : torch.Tensor
        Probability that each point is visible, shape ``(T, N)``; 0 on frames it was not tracked on.
    confidence : torch.Tensor
        Confidence in each position, in ``[0, 1]``, same shape; 0 on such frames.
    motion : torch.Tensor
        Probability that each point has moved in the world since its query frame, same shape; 0 on such frames.
    """

    points: torch.Tensor
    visibility: torch.Tensor
    confidence: torch.Tensor
    motion: torch.Tensor

    @classmethod
    def untracked(cls, num_frames: int, num_points: int, device: torch.device) -> "ClipTracks":
        """
        Build tracks without any position, to be filled with :meth:`write`.

        Parameters
        ----------
        num_frames : int
            Number of frames.
        num_points : int
            Number of points.
        device : torch.device
            Device of the tensors.

        Returns
        -------
        ClipTracks
            NaN points and zero probabilities.
        """
        return cls(
            points=torch.full((num_frames, num_points, 2), float("nan"), device=device),
            visibility=torch.zeros(num_frames, num_points, device=device),
            confidence=torch.zeros(num_frames, num_points, device=device),
            motion=torch.zeros(num_frames, num_points, device=device),
        )

    def write(self, tracks: "ClipTracks", frame_indices: torch.Tensor, point_indices: torch.Tensor) -> None:
        """
        Copy the last frames and first points of other tracks into these, in place.

        Parameters
        ----------
        tracks : ClipTracks
            Tracks of a clip: leading frames to ignore, then one per entry of ``frame_indices``; the points of
            ``point_indices``, then support points to ignore.
        frame_indices : torch.Tensor
            Frames of these tracks to write, shape ``(F,)``.
        point_indices : torch.Tensor
            Points of these tracks to write, shape ``(P,)``.
        """
        rows, columns = frame_indices[:, None], point_indices[None]
        first_frame: int = tracks.points.shape[0] - len(frame_indices)
        num_points: int = len(point_indices)
        for target, source in (
            (self.points, tracks.points),
            (self.visibility, tracks.visibility),
            (self.confidence, tracks.confidence),
            (self.motion, tracks.motion),
        ):
            target[rows, columns] = source[first_frame:, :num_points].to(target)

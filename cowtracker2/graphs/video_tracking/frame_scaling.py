from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
import torch


@dataclass(frozen=True)
class FrameScaling:
    """
    Resizing of a video to the input size of the network, and mapping of coordinates between both.

    On both sides whole coordinates are the centers of pixels.

    Parameters
    ----------
    frame_size : tuple[int, int]
        ``(height, width)`` of the frames of the video.
    input_size : tuple[int, int]
        ``(height, width)`` the network takes.
    """

    frame_size: tuple[int, int]
    input_size: tuple[int, int] = (384, 640)

    def __post_init__(self) -> None:
        if min(*self.frame_size, *self.input_size) <= 0:
            raise ValueError(f"Sizes must be positive, got {self}.")

    def resize(self, frames: npt.NDArray[np.uint8]) -> torch.Tensor:
        """
        Resize a video bilinearly without antialiasing, with OpenCV as upstream does.

        Parameters
        ----------
        frames : npt.NDArray[np.uint8]
            RGB frames, shape ``(T, height, width, 3)``.

        Returns
        -------
        torch.Tensor
            ``uint8`` frames on the CPU, shape ``(T, 3, H, W)``.

        Raises
        ------
        ValueError
            If the frames do not have ``frame_size``.
        """
        if frames.ndim != 4 or frames.shape[1:] != (*self.frame_size, 3):
            raise ValueError(f"frames must have shape (T, {self.frame_size}, 3), got {frames.shape}.")
        height, width = self.input_size
        resized: npt.NDArray[np.uint8] = np.empty((len(frames), height, width, 3), dtype=np.uint8)
        for index, frame in enumerate(frames):
            cv2.resize(frame, (width, height), dst=resized[index], interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(resized).permute(0, 3, 1, 2).contiguous()

    def to_input(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Map points of a frame to the input of the network.

        Parameters
        ----------
        points : npt.NDArray[np.float64]
            ``[x, y]`` in pixels of the frames, shape ``(..., 2)``.

        Returns
        -------
        npt.NDArray[np.float64]
            ``[x, y]`` in pixels of the input size.
        """
        return self._rescale(points, self.frame_size, self.input_size)

    def to_frame(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Map points of the input of the network to a frame.

        Parameters
        ----------
        points : npt.NDArray[np.float64]
            ``[x, y]`` in pixels of the input size, shape ``(..., 2)``.

        Returns
        -------
        npt.NDArray[np.float64]
            ``[x, y]`` in pixels of the frames.
        """
        return self._rescale(points, self.input_size, self.frame_size)

    @staticmethod
    def _rescale(
        points: npt.NDArray[np.float64], source: tuple[int, int], target: tuple[int, int]
    ) -> npt.NDArray[np.float64]:
        scale: npt.NDArray[np.float64] = np.array(target[::-1], np.float64) / np.array(source[::-1], np.float64)
        return (points + 0.5) * scale - 0.5

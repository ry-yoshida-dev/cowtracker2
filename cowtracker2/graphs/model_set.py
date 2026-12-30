from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from torch import nn

from cowtracker2.graphs.clip_encoder import CowTracker2ClipEncoder
from cowtracker2.graphs.config import CowTracker2Config
from cowtracker2.graphs.feature_decoder import CowTracker2FeatureDecoder
from cowtracker2.graphs.matrix_precision import MatrixPrecision
from cowtracker2.graphs.track_head import CowTracker2TrackHead
from cowtracker2.graphs.video_tracking.clip_tracks import ClipTracks
from cowtracker2.graphs.weights import CowTracker2Weights


@dataclass(frozen=True, eq=False)
class CowTracker2Graphs:
    """
    The modules of a CoWTracker2 checkpoint, run by PyTorch: the :class:`ClipModels` a video tracker takes.

    Parameters
    ----------
    clip_encoder : CowTracker2ClipEncoder
        Encodes the frames of a clip together.
    feature_decoder : CowTracker2FeatureDecoder
        Turns the encoded frames into feature maps.
    track_head : CowTracker2TrackHead
        Tracks points on the feature maps.
    decoder_batch_size : int
        Most frames decoded at once; upstream takes 8.
    """

    clip_encoder: CowTracker2ClipEncoder
    feature_decoder: CowTracker2FeatureDecoder
    track_head: CowTracker2TrackHead
    decoder_batch_size: int = 8

    def __post_init__(self) -> None:
        if self.decoder_batch_size <= 0:
            raise ValueError(f"decoder_batch_size must be positive, got {self.decoder_batch_size}.")

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        precision: MatrixPrecision = MatrixPrecision.BFLOAT16,
        config: CowTracker2Config | None = None,
    ) -> Self:
        """
        Load a local file; nothing is downloaded.

        ``float32`` weights stay mapped to the file, which must therefore not change; those converted to ``bfloat16``
        are converted one by one, so the checkpoint is never held in memory twice.

        Parameters
        ----------
        path : Path
            ``cowtracker2.safetensors`` of the Hugging Face repository ``facebook/cowtracker2``.
        precision : MatrixPrecision
            Type of matrix products and convolutions; the default is that of the paper.
        config : CowTracker2Config | None
            Architecture; None takes that of the released checkpoint.

        Returns
        -------
        Self
            Modules in evaluation mode on the CPU.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file cannot be read or its weights do not fit the architecture.
        """
        architecture: CowTracker2Config = config or CowTracker2Config()
        weights: CowTracker2Weights = CowTracker2Weights.read(path)
        with torch.device("meta"):
            graphs: Self = cls(
                CowTracker2ClipEncoder(architecture),
                CowTracker2FeatureDecoder(architecture),
                CowTracker2TrackHead(architecture),
            )
        weights.load_into(
            {
                graphs.clip_encoder: graphs.clip_encoder.checkpoint_prefixes,
                graphs.feature_decoder: graphs.feature_decoder.checkpoint_prefixes,
                graphs.track_head: graphs.track_head.checkpoint_prefixes,
            }
        )
        del weights
        for module in graphs.modules:
            module.eval().requires_grad_(False)
            precision.apply_to(module)
        return graphs

    @property
    def modules(self) -> tuple[nn.Module, ...]:
        """The three modules, in the order they run."""
        return self.clip_encoder, self.feature_decoder, self.track_head

    def to(self, device: torch.device) -> Self:
        """
        Move the modules to a device.

        Parameters
        ----------
        device : torch.device
            Target device.

        Returns
        -------
        Self
            These modules, moved in place.
        """
        for module in self.modules:
            module.to(device)
        return self

    @torch.inference_mode()
    def encode_clip(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Turn the frames of a clip into feature maps.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 1]`` at the input size, shape ``(S, 3, H, W)`` with at least 2 frames.

        Returns
        -------
        torch.Tensor
            Feature maps, shape ``(S, C, H / 2, W / 2)``.
        """
        clip_features: torch.Tensor = self.clip_encoder(frames)
        return torch.cat(
            [
                self.feature_decoder(features, batch)
                for features, batch in zip(self._batches(clip_features), self._batches(frames), strict=True)
            ]
        )

    @torch.inference_mode()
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
            Tracks of the points.
        """
        points, visibility, confidence, motion = self.track_head(feature_maps, query_points)
        return ClipTracks(points=points, visibility=visibility, confidence=confidence, motion=motion)

    def _batches(self, values: torch.Tensor) -> list[torch.Tensor]:
        size: int = self.decoder_batch_size
        return [values[start : start + size] for start in range(0, len(values), size)]

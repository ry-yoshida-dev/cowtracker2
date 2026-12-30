from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional

from cowtracker2.graphs.config import CowTracker2Config
from cowtracker2.graphs.point_refinement import PointRefiner, sample_features


class CowTracker2TrackHead(nn.Module):
    """
    Tracks points of the first frame of a clip through all its frames.

    The points attend to each other, so the result for one depends on which others are tracked with it.

    Inputs (:attr:`input_names`):

    - ``feature_maps``: ``(S, feature_width, H / 2, W / 2)`` from :class:`CowTracker2FeatureDecoder`, at least 2 frames.
    - ``query_points``: ``(N, 2)`` ``float32`` ``[x, y]`` in pixels of the first frame at the input size; whole numbers
      are the centers of pixels.

    Outputs (:attr:`output_names`), ``float32``:

    - ``points``: ``(S, N, 2)`` ``[x, y]`` in the same pixels; on the first frame exactly the queried ones.
    - ``visibility``: ``(S, N)``, probability that the point is visible.
    - ``confidence``: ``(S, N)``, confidence in the position, in ``[0, 1]``.
    - ``motion``: ``(S, N)``, probability that the point has moved in the world since the first frame.

    Parameters
    ----------
    config : CowTracker2Config
        Architecture.
    """

    input_names: ClassVar[tuple[str, ...]] = ("feature_maps", "query_points")
    output_names: ClassVar[tuple[str, ...]] = ("points", "visibility", "confidence", "motion")
    dynamic_axes: ClassVar[dict[str, dict[int, str]]] = {
        "feature_maps": {0: "num_frames"},
        "query_points": {0: "num_points"},
    }
    checkpoint_prefixes: ClassVar[dict[str, str]] = {"": "tracking_head."}

    def __init__(self, config: CowTracker2Config) -> None:
        super().__init__()
        self.config: CowTracker2Config = config
        refiner = config.point_refiner
        width: int = refiner.feature_width
        self.refine_net: PointRefiner = PointRefiner(refiner)
        self.hidden_conv: nn.Linear = nn.Linear(2 * width, width)
        self.refine_transform: nn.Linear = nn.Linear(refiner.decoder_width // 2 + width, width)
        self.point_flow_head: nn.Sequential = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, 4)
        )
        self.dyn_out: nn.Linear = nn.Linear(2 * width, 1)

    def example_inputs(self, num_frames: int = 3, num_points: int = 2) -> dict[str, torch.Tensor]:
        """
        Build example inputs for export, keyed by :attr:`input_names`.

        Parameters
        ----------
        num_frames : int
            Number of frames.
        num_points : int
            Number of points.

        Returns
        -------
        dict[str, torch.Tensor]
            Inputs on the module's device.
        """
        device: torch.device = self.dyn_out.weight.device
        height, width = self.config.input_size
        return {
            "feature_maps": torch.randn(num_frames, *self.config.feature_map_shape, device=device),
            "query_points": torch.rand(num_points, 2, device=device) * torch.tensor([width, height], device=device),
        }

    def forward(
        self, feature_maps: torch.Tensor, query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Track points.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps of the clip.
        query_points : torch.Tensor
            Points on its first frame.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ``points``, ``visibility``, ``confidence`` and ``motion``.
        """
        dtype: torch.dtype = self.hidden_conv.weight.dtype
        # Rounding maps or coordinates would move the sampled positions, so both stay float32.
        maps: torch.Tensor = feature_maps.float()
        queries: torch.Tensor = query_points.float()
        num_frames: int = maps.shape[0]
        starts: torch.Tensor = (queries / self.config.FEATURE_STRIDE)[None].expand(num_frames, -1, -1)
        templates: torch.Tensor = sample_features(maps[:1], starts[:1]).to(dtype).expand(num_frames, -1, -1)
        embedded: torch.Tensor = self.refine_net.embed_positions(starts[0], (maps.shape[2], maps.shape[3]))

        hidden: torch.Tensor = self.hidden_conv(torch.cat([templates, sample_features(maps, starts).to(dtype)], dim=-1))
        current: torch.Tensor = starts
        update: torch.Tensor = torch.empty(0)
        activated: torch.Tensor = torch.empty(0)
        for _ in range(self.config.point_refiner.num_iterations):
            warped: torch.Tensor = sample_features(maps, current).to(dtype)
            tokens: torch.Tensor = torch.cat([templates, warped, hidden, (current - starts).to(dtype)], dim=-1)
            refined: torch.Tensor = self.refine_net(tokens, embedded)
            hidden = self.refine_transform(torch.cat([refined, hidden], dim=-1))
            activated = functional.relu(self.point_flow_head[0](hidden))
            update = self.point_flow_head[2](activated).float()
            current = current + update[..., :2]
        points: torch.Tensor = current * self.config.FEATURE_STRIDE
        # The query frame is the reference: shift each track so that it starts at the queried point.
        points = points - (points[:1] - queries[None])
        return (
            points,
            update[..., 2].sigmoid(),
            update[..., 3].sigmoid(),
            self.dyn_out(activated).float()[..., 0].sigmoid(),
        )

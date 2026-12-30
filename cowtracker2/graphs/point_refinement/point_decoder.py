from collections.abc import Sequence

import torch
from torch import nn

from cowtracker2.graphs.point_refinement.config import PointRefinerConfig
from cowtracker2.graphs.point_refinement.point_fusion_block import PointFusionBlock


class PointDecoder(nn.Module):
    """
    Fuses the tokens of a point at four depths of the transformer, from the deepest to the shallowest.

    Parameters
    ----------
    config : PointRefinerConfig
        Architecture.
    """

    def __init__(self, config: PointRefinerConfig) -> None:
        super().__init__()
        width: int = config.decoder_width
        self.projects: nn.ModuleList = nn.ModuleList(
            [nn.Linear(config.transformer.width, level_width) for level_width in config.decoder_widths]
        )
        self.layer_rn: nn.ModuleList = nn.ModuleList(
            [nn.Linear(level_width, width, bias=False) for level_width in config.decoder_widths]
        )
        self.refinenet: nn.ModuleList = nn.ModuleList(
            [PointFusionBlock(width, is_merging=index < 3) for index in range(4)]
        )
        self.output_conv1: nn.Linear = nn.Linear(width, width // 2)

    def forward(self, tapped: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Decode tokens.

        Parameters
        ----------
        tapped : Sequence[torch.Tensor]
            Tokens of the four tapped blocks, shape ``(S, N, token width)`` each.

        Returns
        -------
        torch.Tensor
            Shape ``(S, N, decoder_width / 2)``.
        """
        levels: list[torch.Tensor] = [
            reduce(project(tokens))
            for tokens, project, reduce in zip(tapped, self.projects, self.layer_rn, strict=True)
        ]
        fused: torch.Tensor = self.refinenet[3](levels[3])
        for index in (2, 1, 0):
            fused = self.refinenet[index](fused, levels[index])
        output: torch.Tensor = self.output_conv1(fused)
        return output

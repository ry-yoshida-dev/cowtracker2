import dataclasses

import torch
from torch import nn
from torch.nn import functional

from cowtracker2.graphs.dinov3 import TransformerBlock, TransformerConfig
from cowtracker2.graphs.point_refinement.config import PointRefinerConfig
from cowtracker2.graphs.point_refinement.point_decoder import PointDecoder
from cowtracker2.graphs.point_refinement.temporal_block import TemporalBlock


class PointRefiner(nn.Module):
    """
    Transformer over one token per point and frame, alternating attention across points and across frames.

    Parameters
    ----------
    config : PointRefinerConfig
        Architecture.
    """

    time_table: torch.Tensor

    def __init__(self, config: PointRefinerConfig) -> None:
        super().__init__()
        self.config: PointRefinerConfig = config
        width: int = config.transformer.width
        temporal: TransformerConfig = dataclasses.replace(
            config.transformer, normalization_epsilon=config.temporal_normalization_epsilon
        )
        depth: int = config.transformer.depth
        self.blks: nn.ModuleList = nn.ModuleList([TransformerBlock(config.transformer) for _ in range(depth)])
        self.temporal_blocks: nn.ModuleList = nn.ModuleList(
            [TemporalBlock(temporal) for _ in range(depth // config.temporal_interval)]
        )
        self.pos_embed: nn.Parameter = nn.Parameter(torch.zeros(1, config.position_table_side**2, width))
        self.point_embed: nn.Linear = nn.Linear(config.token_width, width)
        self.point_decoder: PointDecoder = PointDecoder(config)
        self.register_buffer("time_table", self._sinusoids(config.time_table_length, width), persistent=False)

    def embed_positions(self, points: torch.Tensor, map_size: tuple[int, int]) -> torch.Tensor:
        """
        Embed the positions of the points on their query frame.

        Parameters
        ----------
        points : torch.Tensor
            ``[x, y]`` in cells of the feature map, shape ``(N, 2)``, ``float32``.
        map_size : tuple[int, int]
            ``(height, width)`` of the feature map.

        Returns
        -------
        torch.Tensor
            Shape ``(N, width)``, ``float32``.
        """
        side, cell = self.config.position_table_side, self.config.position_cell_size
        rows, columns = map_size[0] // cell, map_size[1] // cell
        table: torch.Tensor = torch.unflatten(self.pos_embed.float(), 1, (side, side)).permute(0, 3, 1, 2)
        if (rows, columns) != (side, side):
            table = functional.interpolate(
                table, scale_factor=(rows / side, columns / side), mode="bicubic", align_corners=False
            )
        cells: torch.Tensor = (points - (cell - 1) / 2.0) / cell
        grid: torch.Tensor = torch.stack(
            [2.0 * cells[:, 0] / max(columns - 1, 1) - 1.0, 2.0 * cells[:, 1] / max(rows - 1, 1) - 1.0], dim=-1
        )
        sampled: torch.Tensor = functional.grid_sample(
            table, grid[None, :, None], mode="bilinear", padding_mode="border", align_corners=True
        )
        return sampled[0, :, :, 0].transpose(0, 1)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Refine the tokens once.

        Parameters
        ----------
        tokens : torch.Tensor
            Shape ``(S, N, token_width)`` with at least 2 frames, in the type of the weights.
        positions : torch.Tensor
            Embedded positions of the points, shape ``(N, width)``.

        Returns
        -------
        torch.Tensor
            Shape ``(S, N, decoder_width / 2)``.
        """
        hidden: torch.Tensor = self.point_embed(tokens)
        times: torch.Tensor = functional.interpolate(
            self.time_table.transpose(0, 1)[None], size=tokens.shape[0], mode="linear", align_corners=False
        )[0].transpose(0, 1)
        hidden = hidden + times[:, None].to(hidden.dtype) + positions[None].to(hidden.dtype)
        tapped: list[torch.Tensor] = []
        for index, block in enumerate(self.blks):
            hidden = block(hidden)
            if (index + 1) % self.config.temporal_interval == 0:
                hidden = self.temporal_blocks[index // self.config.temporal_interval](hidden)
            if index in self.config.tapped_blocks:
                tapped.append(hidden)
        decoded: torch.Tensor = self.point_decoder(tapped)
        return decoded

    @staticmethod
    def _sinusoids(length: int, width: int) -> torch.Tensor:
        # On the CPU even while a model is built on the meta device, as no checkpoint holds this table.
        cpu: torch.device = torch.device("cpu")
        exponents: torch.Tensor = torch.arange(width // 2, dtype=torch.float64, device=cpu) / (width / 2.0)
        frequencies: torch.Tensor = 1.0 / 10000**exponents
        angles: torch.Tensor = torch.arange(length, dtype=torch.float32, device=cpu)[:, None] * frequencies
        return torch.cat([angles.sin(), angles.cos()], dim=1).float()

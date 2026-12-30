from torch import nn

from cowtracker2.graphs.feature_decoding.fusion_block import FusionBlock


class PyramidLayers(nn.Module):
    """
    Layers of :class:`PyramidFusion` that the checkpoint keeps under one name, from the finest level to the coarsest.

    Parameters
    ----------
    level_widths : tuple[int, int, int, int]
        Channels of the levels.
    width : int
        Channels of the fused features.
    """

    def __init__(self, level_widths: tuple[int, int, int, int], width: int) -> None:
        super().__init__()
        self.layer1_rn: nn.Conv2d = nn.Conv2d(level_widths[0], width, kernel_size=3, padding=1, bias=False)
        self.layer2_rn: nn.Conv2d = nn.Conv2d(level_widths[1], width, kernel_size=3, padding=1, bias=False)
        self.layer3_rn: nn.Conv2d = nn.Conv2d(level_widths[2], width, kernel_size=3, padding=1, bias=False)
        self.layer4_rn: nn.Conv2d = nn.Conv2d(level_widths[3], width, kernel_size=3, padding=1, bias=False)
        self.refinenet1: FusionBlock = FusionBlock(width)
        self.refinenet2: FusionBlock = FusionBlock(width)
        self.refinenet3: FusionBlock = FusionBlock(width)
        self.refinenet4: FusionBlock = FusionBlock(width, is_merging=False)
        self.output_conv1: nn.Conv2d = nn.Conv2d(width, width, kernel_size=3, padding=1)

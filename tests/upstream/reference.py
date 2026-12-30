from pathlib import Path

import pytest
import torch

# safetensors annotates a path without type arguments.
from safetensors.torch import load_file, save_file  # pyright: ignore[reportUnknownVariableType]
from torch import nn
from torch.nn import functional

from cowtracker2.graphs import ClipEncoderConfig, CowTracker2Config, TransformerConfig
from cowtracker2.heads.track_head import TrackHead
from cowtracker2.model import CoWTracker2, _skip_init  # pyright: ignore[reportPrivateUsage]
from cowtracker2.third_party.vggt_omega.models.aggregator import Aggregator

WIDTH = 64
NUM_HEADS = 16
DEPTH = 4
# The depth of the image transformer and the widths after the clip encoder are fixed in upstream's code.
SMALL_CONFIG = CowTracker2Config(
    input_size=(64, 96),
    clip_encoder=ClipEncoderConfig(
        image_transformer=TransformerConfig(width=WIDTH, num_heads=NUM_HEADS, depth=24),
        video_transformer=TransformerConfig(
            width=WIDTH, num_heads=NUM_HEADS, depth=DEPTH, is_query_key_normalized=True
        ),
        register_attention_blocks=(1,),
        tapped_blocks=(0, 1, 2, 3),
    ),
)


# mypy does not follow the imports of upstream, which is not typed.
class SmallUpstream(CoWTracker2):  # type: ignore[misc]
    """Upstream's model with a narrow and shallow backbone and random weights, in float32 unless changed."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        encoder = SMALL_CONFIG.clip_encoder
        self.aggregator = Aggregator(
            embed_dim=WIDTH,
            depth=DEPTH,
            num_heads=NUM_HEADS,
            register_attention_block_indices=list(encoder.register_attention_blocks),
            cached_layer_indices=encoder.tapped_blocks,
        )
        self.tracking_head = TrackHead(dim_in=2 * WIDTH, intermediate_layer_idx=encoder.tapped_blocks)
        self.window_len = 125
        self.window_stride = 125
        self.window_memory = 10
        self.autocast_dtype = torch.float32
        self._randomize()
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def _randomize(self) -> None:
        # Upstream leaves some of these uninitialized and makes others so small that a block would change nothing.
        for name, parameter in self.named_parameters():
            if name.endswith("gamma"):
                parameter.uniform_(0.2, 0.6)
            elif name.endswith(("_token", "_tokens", "pos_embed")):
                parameter.normal_(std=0.5)
            elif name == "tracking_head.point_flow_head.2.weight":
                parameter.mul_(10)
        for name, buffer in self.named_buffers():
            if name.endswith("bias_mask"):
                third = len(buffer) // 3
                buffer.fill_(1)
                buffer[third : 2 * third] = 0


def small_checkpoint(model: SmallUpstream, directory: Path) -> Path:
    """Save the weights as the released checkpoint holds them."""
    path = directory / "small.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in model.state_dict().items()}, path)
    return path


def compute_layer_norm_in_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make autocast on the CPU round where it does on a GPU, which computes layer normalizations in float32."""
    layer_norm = functional.layer_norm

    def in_float32(
        input: torch.Tensor,
        normalized_shape: list[int],
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        return layer_norm(input.float(), normalized_shape, weight, bias, eps)

    monkeypatch.setattr(functional, "layer_norm", in_float32)


def released_model(path: Path) -> CoWTracker2:
    """Load the released weights in ``float32``, mapped to the file instead of copied as upstream's own loading does."""
    with _skip_init():
        model = CoWTracker2()
    model.load_state_dict(load_file(path), assign=True)
    model.autocast_dtype = torch.float32
    return model.eval().requires_grad_(False)

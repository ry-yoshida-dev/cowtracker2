from pathlib import Path
from typing import TypeVar

import pytest
import torch
from torch import nn

from cowtracker2.graphs import (
    ClipEncoderConfig,
    CowTracker2ClipEncoder,
    CowTracker2Config,
    CowTracker2FeatureDecoder,
    CowTracker2TrackHead,
    FeatureDecoderConfig,
    PointRefinerConfig,
    TransformerConfig,
)
from tests.onnx_export import assert_session_matches, export_module

TINY_CONFIG = CowTracker2Config(
    input_size=(64, 96),
    clip_encoder=ClipEncoderConfig(
        image_transformer=TransformerConfig(width=32, num_heads=2, depth=1),
        video_transformer=TransformerConfig(width=32, num_heads=2, depth=4, is_query_key_normalized=True),
        register_attention_blocks=(1,),
        tapped_blocks=(0, 1, 2, 3),
        projection_widths=(8, 8, 16, 16),
    ),
    feature_decoder=FeatureDecoderConfig(fusion_width=16, side_stage_widths=(8, 8, 16, 16), side_width=16),
    point_refiner=PointRefinerConfig(
        feature_width=16,
        transformer=TransformerConfig(width=32, num_heads=2, depth=4, is_layer_scaled=False),
        tapped_blocks=(0, 1, 2, 3),
        decoder_widths=(8, 8, 16, 16),
        decoder_width=16,
        num_iterations=2,
    ),
)
TOLERANCE = 1e-3
ModuleT = TypeVar("ModuleT", bound=nn.Module)


def randomized(module: ModuleT) -> ModuleT:
    torch.manual_seed(2)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name.endswith(("gamma", "_token", "_tokens", "pos_embed")):
                parameter.normal_(std=0.5)
    return module.eval()


def test_clip_encoder_exports_with_dynamic_frames(tmp_path: Path) -> None:
    module = randomized(CowTracker2ClipEncoder(TINY_CONFIG))
    session = export_module(module, module.example_inputs(), tmp_path / "clip_encoder.onnx")
    for num_frames in (2, 3, 9):
        assert_session_matches(module, session, module.example_inputs(num_frames), TOLERANCE)


def test_feature_decoder_exports_with_dynamic_frames(tmp_path: Path) -> None:
    module = randomized(CowTracker2FeatureDecoder(TINY_CONFIG))
    session = export_module(module, module.example_inputs(), tmp_path / "feature_decoder.onnx")
    for num_frames in (1, 3, 8):
        assert_session_matches(module, session, module.example_inputs(num_frames), TOLERANCE)


def test_track_head_exports_with_dynamic_frames_and_points(tmp_path: Path) -> None:
    module = randomized(CowTracker2TrackHead(TINY_CONFIG))
    session = export_module(module, module.example_inputs(), tmp_path / "track_head.onnx")
    for num_frames, num_points in ((2, 1), (3, 2), (9, 40)):
        assert_session_matches(module, session, module.example_inputs(num_frames, num_points), TOLERANCE)


def test_encoder_refuses_frames_of_another_size() -> None:
    module = CowTracker2ClipEncoder(TINY_CONFIG)
    with pytest.raises(ValueError, match="must have shape"):
        module(torch.rand(3, 3, 32, 96))

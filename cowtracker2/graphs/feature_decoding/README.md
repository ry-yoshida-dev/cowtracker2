# feature_decoding

## Overview

Parts of `FeatureDecoder`: the fusion of the levels of the clip encoder and the network on the frames themselves.

## Components

| Component | Responsibility |
|---|---|
| [config.py](config.py) | `FeatureDecoderConfig`: architecture |
| [pyramid_fusion.py](pyramid_fusion.py) | `PyramidFusion`: four levels of the clip encoder to one map per frame |
| [pyramid_layers.py](pyramid_layers.py) | `PyramidLayers`: its layers, grouped as in the checkpoint |
| [fusion_block.py](fusion_block.py) | `FusionBlock`: merging of one level and enlargement |
| [residual_unit.py](residual_unit.py) | `ResidualUnit`: refinement of a map |
| [side_network.py](side_network.py) | `SideNetwork`: frames to detail features |
| [side_block.py](side_block.py) | `SideBlock`: its residual block |

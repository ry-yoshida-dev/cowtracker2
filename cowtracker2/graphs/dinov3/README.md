# dinov3

## Overview

The transformer block of every part of the network, and the DINOv3 image transformer the clip encoder starts with. These files rewrite `third_party/vggt_omega/models/layers` and are under the [DINOv3 License](LICENSE.md) in addition to the [license of the repository](../../../LICENSE).

## Components

| Component | Responsibility |
|---|---|
| [image_transformer.py](image_transformer.py) | `ImageTransformer`: images to patch tokens, each image on its own |
| [patch_embedding.py](patch_embedding.py) | `PatchEmbedding`: one token per patch |
| [transformer_config.py](transformer_config.py) | `TransformerConfig`: architecture of a stack of blocks |
| [transformer_block.py](transformer_block.py) | `TransformerBlock`: attention and feed-forward network |
| [self_attention.py](self_attention.py) | `SelfAttention`: attention between the tokens of a sequence |
| [feed_forward.py](feed_forward.py) | `FeedForward`: update of each token on its own |
| [layer_scale.py](layer_scale.py) | `LayerScale`: scale of a residual branch |
| [rotary_embedding.py](rotary_embedding.py) | `RotaryEmbedding`: angles of the patches of a grid |
| [rotation.py](rotation.py) | `Rotation`: rotation of queries and keys by those angles |
| [LICENSE.md](LICENSE.md) | DINOv3 License |

# clip_encoding

## Overview

Parts of `ClipEncoder`: the transformer over the frames of a clip and the projection of its tokens to feature maps.

## Components

| Component | Responsibility |
|---|---|
| [config.py](config.py) | `ClipEncoderConfig`: architecture |
| [video_transformer.py](video_transformer.py) | `VideoTransformer`: attention within and across frames, on DINOv3 features |
| [token_projection.py](token_projection.py) | `TokenProjection`: tokens of the tapped blocks to feature maps |

# point_refinement

## Overview

Parts of `TrackHead`: the sampling of feature maps at points and the transformer that refines the tracks.

## Components

| Component | Responsibility |
|---|---|
| [config.py](config.py) | `PointRefinerConfig`: architecture |
| [feature_sampling.py](feature_sampling.py) | `sample_features`: feature maps read at points |
| [refiner.py](refiner.py) | `PointRefiner`: one refinement of the tokens of all points and frames |
| [temporal_block.py](temporal_block.py) | `TemporalBlock`: attention across the frames of a point |
| [point_decoder.py](point_decoder.py) | `PointDecoder`: tokens at four depths to one feature per point |
| [point_fusion_block.py](point_fusion_block.py) | `PointFusionBlock`: merging of one depth |
| [point_residual_unit.py](point_residual_unit.py) | `PointResidualUnit`: refinement of a feature |

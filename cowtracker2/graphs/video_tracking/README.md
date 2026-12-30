# video_tracking

## Overview

What turns the network, which tracks points of the first frame of a short clip, into a tracker of points queried on any frame of a video. It reproduces upstream's `track_points` and runs the modules through a protocol, so an export in another runtime is tracked with the same code.

## Components

| Component | Responsibility |
|---|---|
| [video_tracker.py](video_tracker.py) | `VideoTracker`: grouping by query frame, both directions, assembly of the tracks |
| [settings.py](settings.py) | `VideoTrackerSettings`: support points, windows and largest group |
| [support_lattice.py](support_lattice.py) | `SupportLattice`: points tracked along with the queried ones |
| [window_plan.py](window_plan.py) | `WindowPlan`: windows of a long clip with their memory frames |
| [clip_window.py](clip_window.py) | `ClipWindow`: frames of one window |
| [clip_models.py](clip_models.py) | `ClipModels`: the network as the tracker calls it |
| [clip_tracks.py](clip_tracks.py) | `ClipTracks`: points, visibility, confidence and motion by frame |
| [frame_scaling.py](frame_scaling.py) | `FrameScaling`: resizing of frames and mapping of coordinates |
| [decision_rule.py](decision_rule.py) | `DecisionRule`: thresholds for visible and moving points |

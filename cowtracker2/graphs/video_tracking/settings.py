from dataclasses import dataclass, field

from cowtracker2.graphs.video_tracking.support_lattice import SupportLattice
from cowtracker2.graphs.video_tracking.window_plan import WindowPlan


@dataclass(frozen=True, kw_only=True)
class VideoTrackerSettings:
    """
    How a video is tracked; the defaults are those of the paper.

    Parameters
    ----------
    support_lattice : SupportLattice | None
        Points tracked along with the queried ones; None tracks these alone, for points dense enough to be their own
        context.
    window_plan : WindowPlan
        How long clips are cut.
    max_point_frames : int | None
        Most points, support points included, times frames tracked at once, which bounds the memory. More points are
        tracked in groups that do not see each other. None never splits them.
    """

    support_lattice: SupportLattice | None = field(default_factory=SupportLattice)
    window_plan: WindowPlan = field(default_factory=WindowPlan)
    max_point_frames: int | None = 48 * 3840

    def __post_init__(self) -> None:
        if self.max_point_frames is not None and self.max_point_frames <= 0:
            raise ValueError(f"max_point_frames must be positive, got {self.max_point_frames}.")

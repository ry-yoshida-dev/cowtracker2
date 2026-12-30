from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ClipWindow:
    """
    Frames of a clip that the network sees at once.

    Parameters
    ----------
    context_frames : tuple[int, ...]
        Frames of earlier windows seen again, the query frame first; empty for the first window.
    first_frame : int
        First frame of the window.
    end_frame : int
        Frame after the last one of the window.
    first_new_frame : int
        First frame the earlier windows did not cover, the first one whose tracks are taken from this window.
    """

    context_frames: tuple[int, ...]
    first_frame: int
    end_frame: int
    first_new_frame: int

    @property
    def frames(self) -> list[int]:
        """Every frame the network sees, in order."""
        return [*self.context_frames, *range(self.first_frame, self.end_frame)]

    @property
    def new_frames(self) -> range:
        """Frames whose tracks are taken from this window."""
        return range(self.first_new_frame, self.end_frame)

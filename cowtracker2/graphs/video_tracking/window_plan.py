from collections.abc import Iterator
from dataclasses import dataclass

from cowtracker2.graphs.video_tracking.clip_window import ClipWindow


@dataclass(frozen=True, kw_only=True)
class WindowPlan:
    """
    How clips too long for the network are cut into windows.

    Each window after the first also sees the query frame and some memory frames: the two before it, and five spread
    over those in between.

    Parameters
    ----------
    length : int
        Most frames of a window; a clip up to this long is one window.
    stride : int
        Frames from the start of a window to that of the next one, at most ``length``.
    max_memory_frames : int
        Most frames a window sees again besides the query frame, the latest ones.
    """

    length: int = 125
    stride: int = 125
    max_memory_frames: int = 10

    def __post_init__(self) -> None:
        if not 0 < self.stride <= self.length:
            raise ValueError(f"stride must be in [1, {self.length}], got {self.stride}.")
        if self.length < 2 or self.max_memory_frames < 1:
            raise ValueError(f"A window needs 2 frames and at least one memory frame, got {self}.")

    def windows(self, num_frames: int) -> Iterator[ClipWindow]:
        """
        Cut a clip.

        Parameters
        ----------
        num_frames : int
            Number of frames of the clip.

        Yields
        ------
        ClipWindow
            Windows in order, together covering the clip.
        """
        start: int = 0
        covered: int = 0
        while covered < num_frames:
            end: int = min(start + self.length, num_frames)
            yield ClipWindow(
                context_frames=self._context(start), first_frame=start, end_frame=end, first_new_frame=covered
            )
            covered = end
            start += self.stride

    def frames_per_pass(self, num_frames: int) -> int:
        """
        Bound the frames the network sees at once.

        Parameters
        ----------
        num_frames : int
            Number of frames of the clip.

        Returns
        -------
        int
            All frames of a clip that is one window; otherwise the length of a window with everything it may see again.
        """
        return num_frames if num_frames <= self.length else self.length + 1 + self.max_memory_frames

    def _context(self, start: int) -> tuple[int, ...]:
        if start == 0:
            return ()
        memory: set[int] = {0, *(index for index in (start - 2, start - 1) if index > 0)}
        if start > 10:
            first, last = 5, start - 3
            memory.update(int(first + (count + 1) * ((last - first) / 6)) for count in range(5))
        return (0, *(index for index in sorted(memory)[-self.max_memory_frames :] if index != 0))

"""
Tracking ID state manager.

Tracks which ByteTrack IDs have already been embedded by DINOv2 so that
the expensive embedding step is skipped for objects seen in prior frames.

No external dependencies — pure Python + stdlib.
"""

from typing import Dict, List, Optional


class IDTracker:
    """
    Decides whether a tracking ID is 'new' (needs DINOv2 embedding)
    or 'known' (label already assigned, skip embedding).

    Typical per-frame loop
    ----------------------
        id_tracker.tick()                          # advance frame counter

        for tracker_id, bbox, mask in detections:
            if id_tracker.is_new(tracker_id):
                label = embed_and_search(crop)     # DINOv2 + FAISS
                id_tracker.mark_seen(tracker_id, label)
            else:
                id_tracker.refresh(tracker_id)     # keep alive
                label = id_tracker.get_label(tracker_id)

            draw(frame, bbox, label)
    """

    def __init__(self, forget_after_frames: int = 90):
        """
        Args:
            forget_after_frames: Frames of absence before an ID is forgotten
                                 and treated as new on reappearance.
                                 Set to 0 to remember IDs forever (until reset).
        """
        self.forget_after_frames = forget_after_frames
        self._frame: int = 0
        self._last_seen: Dict[int, int] = {}   # tracker_id → frame last seen
        self._labels: Dict[int, str] = {}      # tracker_id → product label

    # ── Frame clock ──────────────────────────────────────────────────────────

    def tick(self) -> List[int]:
        """
        Advance the internal frame counter and evict stale IDs.
        Call exactly once at the start of each frame before processing detections.

        Returns the evicted tracker IDs so callers can drop their own per-ID
        state in the same step, instead of leaking it for the whole session.
        """
        self._frame += 1
        if self.forget_after_frames <= 0:
            return []
        stale = [
            tid for tid, last_frame in self._last_seen.items()
            if (self._frame - last_frame) > self.forget_after_frames
        ]
        for tid in stale:
            self._last_seen.pop(tid)
            self._labels.pop(tid, None)
        return stale

    # ── ID queries ────────────────────────────────────────────────────────────

    def is_new(self, tracker_id: int) -> bool:
        """
        Return True if this tracker_id has never been processed
        (or was evicted after disappearing for forget_after_frames frames).
        """
        return tracker_id not in self._last_seen

    def get_label(self, tracker_id: int) -> Optional[str]:
        """
        Return the product label stored for this tracker_id, or None
        if the ID is new or no label has been assigned yet.
        """
        return self._labels.get(tracker_id)

    @property
    def active_count(self) -> int:
        """Number of IDs currently being tracked."""
        return len(self._last_seen)

    @property
    def frame(self) -> int:
        """Current frame index, advanced by tick()."""
        return self._frame

    # ── ID mutations ─────────────────────────────────────────────────────────

    def mark_seen(self, tracker_id: int, label: Optional[str] = None) -> None:
        """
        Record that tracker_id has been processed this frame.

        Call this after the DINOv2 embedding + similarity search finishes
        for a newly detected object.

        Args:
            tracker_id: ByteTrack tracking ID.
            label: Product label returned by the similarity search.
                   Pass None to mark as seen without a label (e.g., 'NEW product').
        """
        self._last_seen[tracker_id] = self._frame
        if label is not None:
            self._labels[tracker_id] = label

    def refresh(self, tracker_id: int) -> None:
        """
        Update the 'last seen' frame for a known ID without changing its label.

        Call this for objects that are already known so they don't expire
        while they remain on screen.
        """
        if tracker_id in self._last_seen:
            self._last_seen[tracker_id] = self._frame

    def update_label(self, tracker_id: int, label: str) -> None:
        """Overwrite the label for an existing tracker_id (e.g. after re-check)."""
        self._labels[tracker_id] = label
        if tracker_id in self._last_seen:
            self._last_seen[tracker_id] = self._frame

    def forget(self, tracker_id: int) -> None:
        """Manually remove a tracker_id so it's treated as new on next appearance."""
        self._last_seen.pop(tracker_id, None)
        self._labels.pop(tracker_id, None)

    def reset(self) -> None:
        """Clear all state. Use when starting a new video or scene."""
        self._last_seen.clear()
        self._labels.clear()
        self._frame = 0
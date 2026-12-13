"""Request-local speculative draft width for gated order-free decoding."""


class DraftPolicy:
    """Adjust the draft cap from recent acceptance at the current width."""

    _MIN_CAP = 3
    _MAX_CAP = 11
    _CAP_STEP = 2
    _FULL_ROUNDS_TO_RAISE = 3
    _WASTEFUL_ROUNDS_TO_LOWER = 2

    def __init__(self):
        self._cap = self._MIN_CAP
        self._full_rounds = 0
        self._wasteful_rounds = 0

    @property
    def cap(self) -> int:
        return self._cap

    def observe(self, proposed: int, accepted: int) -> None:
        """Record the proposed width and the number of accepted draft positions."""
        if proposed != self._cap:
            # An entropy gate, engine limit or block tail can produce a shorter draft.
            return

        if accepted == proposed:
            self._full_rounds += 1
            self._wasteful_rounds = 0
        else:
            self._full_rounds = 0
            if proposed - accepted >= self._CAP_STEP:
                self._wasteful_rounds += 1
            else:
                self._wasteful_rounds = 0

        if self._full_rounds == self._FULL_ROUNDS_TO_RAISE:
            self._cap = min(self._MAX_CAP, self._cap + self._CAP_STEP)
            self._full_rounds = 0
        elif self._wasteful_rounds == self._WASTEFUL_ROUNDS_TO_LOWER:
            self._cap = max(self._MIN_CAP, self._cap - self._CAP_STEP)
            self._wasteful_rounds = 0

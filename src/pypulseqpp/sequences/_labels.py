"""Writer of the label events a block changes."""

from __future__ import annotations

import pypulseqpp as pp
from pypulseqpp import _ext

__all__ = ["Labels"]


class Labels(_ext.LabelWriter):
    """Stateful generator of Pulseq label events.

    Pulseq labels retain their values across blocks until another label event changes
    them. Calling an instance with keyword arguments mapping Pulseq label names to new
    values returns the events required to update the state. An unchanged value generates
    no event. A change equal to the previous change generates an INC event, allowing
    repetitions to reuse one event; any other change generates a SET. Changing ``ONCE``
    resets the state via :meth:`restart`, so all supplied labels generate SET events.
    Identical label statements return the same event object; these events must not be
    modified after generation.

    Examples
    --------
    An unchanged value writes nothing, and a change equal to the label's
    previous change is an INC:

    >>> from pypulseqpp import sequences
    >>> labels = sequences.Labels()
    >>> [[(e.type, e.value) for e in labels(LIN=line)] for line in (0, 2, 4, 4, 3)]
    [[('labelset', 0)], [('labelset', 2)], [('labelinc', 2)], [], [('labelset', 3)]]

    Labels passed together are written in the order given:

    >>> labels = sequences.Labels()
    >>> [(e.label, e.type, e.value) for e in labels(LIN=0, SLC=1)]
    [('LIN', 'labelset', 0), ('SLC', 'labelset', 1)]
    >>> [(e.label, e.type, e.value) for e in labels(LIN=0, SLC=2, ONCE=1)]
    [('LIN', 'labelset', 0), ('SLC', 'labelset', 2), ('ONCE', 'labelset', 1)]
    """

    def __init__(self) -> None:
        super().__init__(pp.make_label)

    def restart(self) -> None:
        """Write every label's next value as a SET, regardless of what was written before.

        Blocks marked ``ONCE`` execute only once, so later repetitions do not execute
        label initialisation within them. Resetting the state forces explicit SET events
        on the next call rather than relying on an initialisation outside the repeating
        part of the scan. The instance resets automatically when it generates an
        ``ONCE`` event; this method is required if a module generates that event itself.

        Examples
        --------
        >>> from pypulseqpp import sequences
        >>> labels = sequences.Labels()
        >>> [e.type for e in labels(LIN=3)], [e.type for e in labels(LIN=3)]
        (['labelset'], [])
        >>> labels.restart()
        >>> [e.type for e in labels(LIN=3)]
        ['labelset']
        """
        self._restart()

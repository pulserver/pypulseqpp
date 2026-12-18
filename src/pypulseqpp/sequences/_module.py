"""Base class of the reusable sequence modules."""

from __future__ import annotations

__all__ = ["SequenceModule", "record_modules"]

import ast
import contextlib
import contextvars
import inspect
import re
import sys
import textwrap
import warnings
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import Any

#: Analyses forwarded to the module's stored sequence.
SEQUENCE_VIEWS = (
    "calculate_kspace",
    "check_timing",
    "paper_plot",
    "test_report",
    "waveforms_and_times",
)


_RECORDED: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "recorded_modules", default=None
)


@contextlib.contextmanager
def record_modules():
    """Collect the sequence modules constructed inside the ``with`` block.

    Yields a list of modules in constructor-completion order; a child module is listed
    before its enclosing module. Nested contexts each record every module constructed
    within them.

    Yields
    ------
    list of SequenceModule
        The modules constructed inside the block, in order of completion.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> import pypulseqpp.sequences as design
    >>> with design.record_modules() as modules:
    ...     exc = design.SpatialSelectiveExcitation(pp.Opts(), 10, 5e-3)
    >>> [module.role for module in modules]
    ['SpatialSelectiveExcitation']
    """
    outer = _RECORDED.get()
    recorded: list = []
    token = _RECORDED.set(recorded)
    try:
        yield recorded
    finally:
        _RECORDED.reset(token)
        if outer is not None:
            outer.extend(recorded)


def _unique(events: tuple) -> list:
    """Return the distinct objects in ``events``, by identity, in first-seen order."""
    seen: dict[int, Any] = {}
    for event in events:
        seen.setdefault(id(event), event)
    return list(seen.values())


def _events_in(values: tuple) -> tuple:
    """Return the RF and gradient events among ``values`` and the lists and tuples in them."""
    found = []
    for value in values:
        items = value if isinstance(value, list | tuple) else (value,)
        found.extend(item for item in items if getattr(item, "type", None) in _COSTED)
    return tuple(found)


#: Event types :func:`pypulseqpp.module_costs` attributes to a module.
_COSTED = ("rf", "trap", "grad")


def _for_role(role: str, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Swap the system argument for the limits of ``role`` (:func:`pypulseqpp.module_system`)."""
    from pypulseq import Opts

    from .._opts import module_system

    if "system" in kwargs and isinstance(kwargs["system"], Opts):
        return args, {**kwargs, "system": module_system(kwargs["system"], role)}
    if args and isinstance(args[0], Opts):
        return (module_system(args[0], role), *args[1:]), kwargs
    return args, kwargs


#: Docstring sections a module inherits from the modules it is built on. With
#: the signature they are the constructor's contract, which a family states
#: once and its variants narrow; the description and every other section stay
#: with the class that wrote them.
_INHERITED_SECTIONS = ("Parameters", "Attributes", "Raises")

_SECTION_HEADING = re.compile(r"^([A-Z][\w ]*)\n-{3,}\n", re.M)


def _super_init_call(init_module: Any) -> tuple[int, set[str]] | None:
    """Positional count and keyword names of the parent ``init_module`` call.

    None when the call does not forward ``**kwargs`` or the source cannot be
    read.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init_module)))
    except (OSError, TypeError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "init_module"
            and isinstance(node.func.value, ast.Call)
            and getattr(node.func.value.func, "id", None) == "super"
        ):
            forwards = any(keyword.arg is None for keyword in node.keywords)
            if not forwards or any(isinstance(arg, ast.Starred) for arg in node.args):
                return None
            return len(node.args), {kw.arg for kw in node.keywords if kw.arg}
    return None


def _constructor_signature(cls: type) -> inspect.Signature:
    """Return the constructor's parameters, with forwarded keywords spelt out.

    A subclass that passes ``**kwargs`` on to its parent's ``init_module``
    takes the parent's parameters too, less those it passes itself.
    """
    parent = next((k for k in cls.__mro__[1:] if "__signature__" in vars(k)), None)
    if "init_module" not in vars(cls) and parent is not None:
        return parent.__signature__
    parameters = list(inspect.signature(cls.init_module).parameters.values())[1:]
    if not parameters or parameters[-1].kind is not inspect.Parameter.VAR_KEYWORD:
        return inspect.Signature(parameters)
    call = _super_init_call(cls.init_module)
    if parent is None or call is None:
        return inspect.Signature(parameters)
    n_positional, passed = call
    skipped = passed | {parameter.name for parameter in parameters}
    forwarded = [
        parameter
        if parameter.kind is inspect.Parameter.VAR_KEYWORD
        else parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY)
        for parameter in list(parent.__signature__.parameters.values())[n_positional:]
        if parameter.name not in skipped
        and parameter.kind is not inspect.Parameter.VAR_POSITIONAL
    ]
    return inspect.Signature([*parameters[:-1], *forwarded])


def _doc_sections(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a docstring into its description and its sections, by heading."""
    parts = _SECTION_HEADING.split(inspect.cleandoc(doc or ""))
    return parts[0].strip(), {
        heading: body.strip("\n")
        for heading, body in zip(parts[1::2], parts[2::2], strict=True)
    }


def _section_entries(body: str) -> list[str]:
    """Split a section into entries: an unindented line and the lines under it."""
    entries: list[str] = []
    for line in body.splitlines():
        if line[:1].strip():
            entries.append(line)
        elif entries:
            entries[-1] += "\n" + line
    return [entry.rstrip() for entry in entries]


def _entry_key(entry: str) -> str:
    return entry.partition("\n")[0].partition(" : ")[0]


def _constructor_doc(cls: type) -> str | None:
    """Compose the class docstring from the modules ``cls`` is built on.

    The description is the class's own, followed by what the private classes
    directly above it add to their summaries: a private class has no page of
    its own to say it on. Parameters, Attributes and Raises gather over every
    ancestor below :class:`SequenceModule`: the nearest entry of a name wins,
    except that an exception lists every class's conditions, nearest first.
    Parameters follow the signature, and an inherited one the signature no
    longer takes is dropped.
    """
    ancestors = [
        klass
        for klass in cls.__mro__
        if issubclass(klass, SequenceModule) and klass is not SequenceModule
    ]
    chain = [_doc_sections(vars(klass).get("_written_doc")) for klass in ancestors]
    description, own = chain[0]
    if description:
        for klass, (text, _) in zip(ancestors[1:], chain[1:], strict=True):
            if not klass.__name__.startswith("_"):
                break
            extended = text.partition("\n\n")[2].strip()
            if extended:
                description += "\n\n" + extended
    else:
        description = next((text for text, _ in chain[1:] if text), "")

    position = {
        ("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "")
        + p.name: index
        for index, p in enumerate(cls.__signature__.parameters.values())
    }

    def taken(entry: str) -> list[int]:
        return [
            position[name.strip()]
            for name in _entry_key(entry).split(",")
            if name.strip() in position
        ]

    sections = {}
    for heading in _INHERITED_SECTIONS:
        merged: dict[str, str] = {}
        for depth in reversed(range(len(chain))):
            for entry in _section_entries(chain[depth][1].get(heading, "")):
                key = _entry_key(entry)
                if heading == "Parameters" and depth and not taken(entry):
                    continue
                if heading == "Raises" and key in merged:
                    head, _, conditions = entry.partition("\n")
                    merged[key] = (
                        f"{head}\n{conditions}\n" + merged[key].partition("\n")[2]
                    )
                    continue
                merged[key] = entry
        entries = list(merged.values())
        if heading == "Parameters":
            entries.sort(key=lambda entry: min(taken(entry), default=len(position)))
        sections[heading] = "\n".join(entries)
    sections.update(
        (heading, body)
        for heading, body in own.items()
        if heading not in _INHERITED_SECTIONS
    )
    blocks = [
        description,
        *(f"{h}\n{'-' * len(h)}\n{body}" for h, body in sections.items() if body),
    ]
    return "\n\n".join(block for block in blocks if block) or None


class SequenceModule(ABC):
    """A reusable block layout with named, mutable event templates.

    Subclasses assign ``self.seq`` and add blocks in ``init_module``. Events
    are published from the constructor's locals onto ``events`` and onto the
    module itself. Repeated references are deduplicated by identity: one
    distinct object becomes a scalar event, several become a list in
    first-seen order. :meth:`register` preserves the supplied structure,
    including one-element lists.

    Parameters
    ----------
    *args, **kwargs
        Forwarded to :meth:`init_module`.
    role : str, default=None
        Keyword only.

    Attributes
    ----------
    events : types.SimpleNamespace
        Published events. Use this namespace when a name conflicts with a
        module attribute; publication warns about conflicts.
    center : float
        Timing reference (s) from the module start, set by the subclass:
        typically an RF centre or an echo.
    role : str
        Identifier used to resolve the module-specific system limits.

    Notes
    -----
    ``blocks`` retains the original event objects for replay. Mutating
    those objects does not rewrite the stored sequence used for analysis.
    Of the sequence's methods, only ``calculate_kspace``, ``check_timing``,
    ``paper_plot``, ``test_report`` and ``waveforms_and_times`` are forwarded
    to ``seq``.

    ``*args``: the system limits, the first argument or ``system``, are first replaced
    by :func:`pypulseqpp.module_system` of the module's role.

    ``role``: identifier for module-specific system limits
    (:func:`pypulseqpp.with_module_caps`), defaulting to the class name. Instances of
    the same class share these limits unless different roles are specified.


    Examples
    --------
    A subclass assigns ``seq`` and adds its blocks; the constructor's locals
    are published under their own names and on ``events``:

    >>> import pypulseqpp as pp
    >>> import pypulseqpp.sequences as design
    >>> class OneTrapezoid(design.SequenceModule):
    ...     def init_module(self, system):
    ...         self.seq = pp.Sequence(system=system)
    ...         gx = pp.make_trapezoid("x", area=500, system=system)
    ...         self.seq.add_block(gx)
    ...         self.center = 0.5 * pp.calc_duration(gx)
    >>> module = OneTrapezoid(pp.Opts())
    >>> module.gx.channel, len(module.blocks)
    ('x', 1)
    >>> module.gx is module.events.gx
    True
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # The constructor forwards its arguments to init_module, so these are
        # what help(), inspect.signature and the API pages report.
        cls.__signature__ = _constructor_signature(cls)
        cls._written_doc = vars(cls).get("__doc__")
        cls.__doc__ = _constructor_doc(cls)

    def __init__(self, *args: Any, role: str | None = None, **kwargs: Any) -> None:
        self.role = type(self).__name__ if role is None else str(role)
        args, kwargs = _for_role(self.role, args, kwargs)
        self._borrowed = _events_in((*args, *kwargs.values()))
        self._seq = None
        self._blocks: list[tuple] = []
        self._played: dict[int, Any] = {}
        self._init_frame = None
        self._named: set[str] = set()
        self._mirrored: set[str] = set()
        self._duration: float | None = None
        self.events = SimpleNamespace()
        self.center = 0.0

        self.init_module(*args, **kwargs)

        self._finalize()
        recorded = _RECORDED.get()
        if recorded is not None:
            recorded.append(self)

    @abstractmethod
    def init_module(self, *args: Any, **kwargs: Any) -> None:
        """Build the module's block layout; implemented by the subclass.

        Assign ``self.seq``, add blocks to it, and set ``center`` if the
        module is timed against something other than its own start. Events are
        published automatically; nothing has to be returned.

        Parameters
        ----------
        *args, **kwargs : object
            Constructor arguments documented by the subclass.
        """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @property
    def seq(self):
        """Sequence holding the module's construction-time block layout.

        Assigning a ``Sequence`` enables block recording. Later changes to the
        event templates affect replay through ``blocks``, not this stored
        sequence.
        """
        return self._seq

    @seq.setter
    def seq(self, sequence) -> None:
        from pypulseqpp import Sequence

        if not isinstance(sequence, Sequence):
            raise TypeError(
                f"a module's seq must be a pypulseqpp.Sequence, not {type(sequence).__name__}"
            )
        sequence.__class__ = _recording_sequence_class()
        sequence.__dict__.pop("add_block", None)
        sequence._module = self
        self._seq = sequence

    def _find_init_frame(self) -> None:
        """Retain the active ``init_module`` frames of this instance.

        Their final locals, from the subclass and its bases, are published
        by :meth:`_finalize`, which releases the frames.
        """
        targets = {
            getattr(init, "__code__", None)
            for init in (
                getattr(klass, "init_module", None) for klass in type(self).__mro__
            )
            if init is not None
        }
        frames = []
        frame = sys._getframe(2)
        while frame is not None:
            if frame.f_code in targets and frame.f_locals.get("self") is self:
                frames.append(frame)
            frame = frame.f_back
        self._init_frame = frames

    def _finalize(self) -> None:
        name = type(self).__name__
        if self._seq is None:
            raise TypeError(f"{name}.init_module never assigned self.seq")
        if not self._blocks:
            raise TypeError(f"{name}.init_module added no blocks to self.seq")

        # Innermost frame first, so that where a subclass and its base both
        # bind a name, the subclass's meaning is the one published.
        for frame in self._init_frame or ():
            self._publish_locals(frame.f_locals)
        self._init_frame = None  # the constructor and its locals are free to go

        if not vars(self.events):
            warnings.warn(
                f"{name} published no events: nothing it added to self.seq was named by a local "
                f"variable of {name}.init_module. Call self.publish() from wherever the events "
                "were built, or name them with self.register(name=event).",
                stacklevel=3,
            )

    def _publish_locals(self, namespace) -> None:
        for name, value in namespace.items():
            if name.startswith("_") or value is self:
                continue
            items = tuple(value) if isinstance(value, list | tuple) else (value,)
            played = tuple(item for item in items if id(item) in self._played)
            if not played:
                continue
            if name in self._named:
                continue
            self._set_event(name, played)

    def publish(self, **named: Any) -> None:
        """Publish events from the caller's locals and register keyword aliases.

        For construction helpers whose locals are not captured automatically.
        Keyword aliases take precedence over automatic names.

        Parameters
        ----------
        **named : object
            Events to publish under the specified names, irrespective of the local
            variable names.
        """
        self._publish_locals(sys._getframe(1).f_locals)
        self.register(**named)

    def register(self, **events: Any) -> None:
        """Publish named events, whether or not they were added to a block.

        The supplied container structure is preserved, and the names override
        automatic publication.

        Parameters
        ----------
        **events : object
            Events to publish under the names given. A list or tuple is
            published as it stands.
        """
        for name, event in events.items():
            self._publish(name, event)
            self._named.add(name)

    def _set_event(self, name: str, played: tuple) -> None:
        """Publish ``played`` under ``name``, collapsed to a single object where there is one."""
        unique = _unique(played)
        self._publish(name, unique[0] if len(unique) == 1 else unique)

    def _publish(self, name: str, event: Any) -> None:
        """Mirror an event on the module and events, warning on name conflicts."""
        self._warn_if_shadowed(name)
        setattr(self.events, name, event)
        vars(self)[name] = event
        self._mirrored.add(name)

    def _warn_if_shadowed(self, name: str) -> None:
        if name in self._mirrored:
            return  # published before: this is a re-publication, not a clash
        if name in vars(self) or hasattr(type(self), name) or name in SEQUENCE_VIEWS:
            warnings.warn(
                f"{type(self).__name__} publishes an event called {name!r}, which is also a "
                f"module attribute; reach it as .events.{name}",
                stacklevel=4,
            )

    # ------------------------------------------------------------------
    # Reading the result
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        """Resolve the forwarded sequence analyses, then published event names."""
        if name.startswith("_"):
            # Never route dunder or private lookups: copy, pickle and inspect
            # probe for those, and answering would answer for the module.
            raise AttributeError(name)
        if name in SEQUENCE_VIEWS:
            sequence = object.__getattribute__(self, "_seq")
            if sequence is not None:
                return getattr(sequence, name)
        try:
            events = object.__getattribute__(self, "events")
        except AttributeError:
            raise AttributeError(name) from None
        try:
            return getattr(events, name)
        except AttributeError:
            raise AttributeError(
                f"{type(self).__name__!r} module has no attribute or event {name!r}"
            ) from None

    def __dir__(self):
        return sorted(
            set(super().__dir__()) | set(vars(self.events)) | set(SEQUENCE_VIEWS)
        )

    @property
    def blocks(self) -> list[tuple]:
        """Block tuples in execution order, referencing the original event objects.

        The list is a copy; the events in it are shared with the published
        templates.
        """
        return list(self._blocks)

    @property
    def duration(self) -> float:
        """Duration of the module (s).

        Sum of the block durations, unless the module explicitly assigns an analytically
        calculated duration.
        """
        if self._duration is not None:
            return self._duration
        return float(self._seq.duration()[0])

    @duration.setter
    def duration(self, value: float) -> None:
        self._duration = float(value)


# Construct lazily to avoid importing Sequence during package initialisation.
_RECORDING_SEQUENCE = None


def _recording_sequence_class():
    """Return a Sequence subclass that records event identities and block tuples."""
    global _RECORDING_SEQUENCE
    if _RECORDING_SEQUENCE is None:
        from pypulseqpp import Sequence

        class _ModuleSequence(Sequence):
            def add_block(self, *events):
                module = self._module
                if module._init_frame is None:
                    module._find_init_frame()
                module._blocks.append(events)
                for event in events:
                    module._played.setdefault(id(event), event)
                return super().add_block(*events)

        _RECORDING_SEQUENCE = _ModuleSequence
    return _RECORDING_SEQUENCE

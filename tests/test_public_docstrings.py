"""Every public object states Parameters, Returns and a runnable Examples section."""

import contextlib
import doctest
import importlib
import inspect
import io
import re

import matplotlib
import pytest

# Examples that draw a figure run without a display.
matplotlib.use("Agg")

MODULES = [
    "pypulseqpp",
    "pypulseqpp.cli",
    "pypulseqpp.io",
    "pypulseqpp.plot",
    "pypulseqpp.safety",
    "pypulseqpp.sequences",
]


def _public():
    for name in MODULES:
        module = importlib.import_module(name)
        for attribute in module.__all__:
            if attribute.startswith("__"):
                continue
            obj = getattr(module, attribute)
            if inspect.ismodule(obj):
                obj = getattr(obj, "main", obj)
            if (
                inspect.isfunction(obj)
                or inspect.isclass(obj)
                or inspect.isroutine(obj)
            ):
                yield pytest.param(obj, id=f"{name}.{attribute}")


def _arguments(obj):
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return True
    return any(
        name not in {"self", "cls"}
        and parameter.kind
        not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        for name, parameter in parameters.items()
    )


def _returns_nothing(obj):
    if inspect.isclass(obj):
        return True
    try:
        return inspect.signature(obj).return_annotation in {None, "None"}
    except (TypeError, ValueError):
        return False


def _has(doc, section):
    return f"\n{section}\n{'-' * len(section)}\n" in f"\n{doc}\n"


@pytest.mark.parametrize("obj", list(_public()))
def test_a_public_object_has_parameters_returns_and_examples(obj):
    doc = inspect.getdoc(obj) or ""
    missing = []
    if _arguments(obj) and not (
        _has(doc, "Parameters")
        or _has(doc, "Other Parameters")
        or (inspect.isclass(obj) and _has(doc, "Attributes"))
    ):
        missing.append("Parameters")
    if not _returns_nothing(obj) and not (_has(doc, "Returns") or _has(doc, "Yields")):
        missing.append("Returns")
    if not _has(doc, "Examples"):
        missing.append("Examples")
    assert not missing, f"{obj.__module__}.{obj.__qualname__} lacks {missing}"


@pytest.mark.parametrize("obj", list(_public()))
def test_the_examples_of_a_public_object_run(obj):
    doc = inspect.getdoc(obj) or ""
    parser = doctest.DocTestParser()
    test = parser.get_doctest(doc, {}, obj.__qualname__, None, 0)
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runner.run(test, out=out.write)
    assert runner.failures == 0, out.getvalue()


#: Sections whose entries are read as one-line-ish descriptions.
_ENTRY_SECTIONS = {"Parameters", "Other Parameters", "Returns", "Yields", "Attributes"}

#: Longest description of one entry, in docstring lines.
DESCRIPTION_LINES = 2


def _entries(doc):
    """``(section, heading, description lines)`` of every entry in ``doc``."""
    lines = doc.splitlines()
    section, found = None, []
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            section = line.strip()
            continue
        if re.fullmatch(r"-{3,}", line.strip()) or section not in _ENTRY_SECTIONS:
            continue
        if line and not line.startswith(" "):
            found.append([section, line.strip(), 0])
        elif line.strip() and found:
            found[-1][2] += 1
    return found


def _documented():
    for param in _public():
        (obj,) = param.values
        yield param
        if inspect.isclass(obj):
            for name, member in vars(obj).items():
                if name.startswith("_"):
                    continue
                target = member.fget if isinstance(member, property) else member
                target = getattr(target, "__func__", target)
                if callable(target) and getattr(target, "__doc__", None):
                    yield pytest.param(target, id=f"{param.id}.{name}")


@pytest.mark.parametrize("obj", list(_documented()))
def test_every_parameter_and_return_is_described_in_two_lines(obj):
    doc = inspect.getdoc(obj) or ""
    long = [
        f"{section}: {heading} ({count} lines)"
        for section, heading, count in _entries(doc)
        if count > DESCRIPTION_LINES
    ]
    assert not long, "\n".join(long)

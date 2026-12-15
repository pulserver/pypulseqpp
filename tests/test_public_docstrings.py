"""Every public object states Parameters, Returns and a runnable Examples section."""

import contextlib
import doctest
import importlib
import inspect
import io

import pytest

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

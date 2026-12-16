"""A shipped sequence function is written with the public calls of the package alone."""

import ast
from pathlib import Path

import pytest

SEQUENCES = sorted(
    Path(__file__).parents[1].joinpath("examples/sequence").glob("*_sequence.py")
)


def _private_reaches(path):
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "pypulseqpp":
                if any(part.startswith("_") for part in parts[1:]):
                    found.append((node.lineno, node.module))
                found += [
                    (node.lineno, f"{node.module}.{alias.name}")
                    for alias in node.names
                    if alias.name.startswith("_")
                ]
        elif isinstance(node, ast.Import):
            found += [
                (node.lineno, alias.name)
                for alias in node.names
                if alias.name.startswith("pypulseqpp.")
                and any(part.startswith("_") for part in alias.name.split(".")[1:])
            ]
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.startswith("__")
            and isinstance(node.value, ast.Name)
            and node.value.id in {"pp", "sequences", "safety", "io", "pypulseqpp"}
        ):
            found.append((node.lineno, f"{node.value.id}.{node.attr}"))
    return found


def test_there_are_shipped_sequences_to_check():
    assert len(SEQUENCES) >= 15


@pytest.mark.parametrize("path", SEQUENCES, ids=lambda path: path.stem)
def test_a_shipped_sequence_imports_nothing_private(path):
    assert _private_reaches(path) == []

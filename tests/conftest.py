"""Repo-level pytest configuration.

This conftest lives above ``tests/<NN>_module/`` directories that are mirrored
verbatim from upstream Harvard cs249r_book by ``bin/update-upstream.sh``.
Two rules:

1. Do not place pytest overrides inside a mirrored module directory: the
   rsync ``--delete --include='*.py'`` step would remove them on the next
   sync.  Put them here instead; pytest auto-discovers this file and
   applies its hooks to every descendant test.
2. Skips listed here target tests that assert the *upstream student
   project layout* (``src/NN_module/NN_module.py``, ``tito`` CLI, notebook
   export), which our Rust-backed port deliberately does not reproduce.
   They are not behavioural contracts for the ``Tensor`` class.
"""

from __future__ import annotations

import pytest


LAYOUT_ONLY_TESTS: tuple[str, ...] = (
    "test_01_tensor_progressive.py::TestModule01Prerequisites::test_environment_setup_working",
    "test_01_tensor_progressive.py::TestProgressiveStack::test_environment_enables_tensor",
)

LAYOUT_SKIP_REASON = (
    "Layout-only test: asserts upstream student-project structure "
    "(src/NN_module/*.py, tito CLI) which the Rust-backed port replaces "
    "with src/*.rs compiled via maturin."
)


def pytest_collection_modifyitems(config, items):
    layout_skip = pytest.mark.skip(reason=LAYOUT_SKIP_REASON)
    for item in items:
        if any(target in item.nodeid for target in LAYOUT_ONLY_TESTS):
            item.add_marker(layout_skip)

"""Pytest configuration for documentation contract tests."""

from __future__ import annotations


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "needs_cli: tests that invoke a built markitai CLI binary via MARKITAI_BIN",
    )

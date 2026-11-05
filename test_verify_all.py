"""Tests for the verifier's real pytest-summary parser."""

from verify_all import parse_pytest_summary


def test_parse_pytest_summary_counts_passes_and_subtests() -> None:
    summary = parse_pytest_summary("119 passed, 38 subtests passed in 13.25s")
    assert summary == {"passed": 119, "subtests": 38, "skipped": 0, "failed": 0, "errors": 0}


def test_parse_pytest_summary_rejects_missing_or_skipped_only_runs() -> None:
    assert parse_pytest_summary("no tests ran") is None
    summary = parse_pytest_summary("2 passed, 1 skipped, 1 failed in 0.20s")
    assert summary == {"passed": 2, "subtests": 0, "skipped": 1, "failed": 1, "errors": 0}

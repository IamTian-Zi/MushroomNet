"""Exercise publication lag without contacting the package index."""
from unittest.mock import Mock

import pytest

from tools import verify_pypi_install as verify


def package(version="1.1.0", digest="correct"):
    return {"metadata": {"version": version},
            "download_info": {"url": f"https://files.pythonhosted.org/m-{version}.whl",
                              "archive_info": {"hashes": {"sha256": digest}}}}


def simulate(monkeypatch, *reports):
    reports = iter(reports)
    attempt = Mock(side_effect=lambda v: verify.check_wheel(
        next(reports), v, {"m-1.1.0.whl": "correct"}))
    sleep = Mock()
    monkeypatch.setattr(verify, "verify_once", attempt)
    monkeypatch.setattr(verify.time, "sleep", sleep)
    return attempt, sleep


def test_stale_wheel_then_current(monkeypatch):
    attempt, sleep = simulate(monkeypatch, package("1.0.0"), package())
    assert verify.verify("1.1.0") == "m-1.1.0.whl"
    assert attempt.call_count == 2
    sleep.assert_called_once_with(15)


def test_stale_index_has_bounded_retries(monkeypatch):
    attempt, sleep = simulate(monkeypatch, *[package("1.0.0")] * 4)
    with pytest.raises(verify.IndexLag, match="selected 1.0.0, expected 1.1.0"):
        verify.verify("1.1.0")
    assert attempt.call_count == 4 and sleep.call_count == 3


@pytest.mark.parametrize("report", [package("1.2.0"), package(digest="wrong"), package("1.1.0rc1")])
def test_unexpected_release_or_hash_fails_immediately(monkeypatch, report):
    attempt, sleep = simulate(monkeypatch, report)
    with pytest.raises(ValueError):
        verify.verify("1.1.0")
    assert attempt.call_count == 1
    sleep.assert_not_called()

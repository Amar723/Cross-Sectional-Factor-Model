"""Persistent token-bucket rate limiter."""

from __future__ import annotations

import json
import time

import pytest

from csfm.data.alpha_vantage_client import RateLimitedError, RateLimiter


def test_acquires_within_caps(tmp_path):
    rl = RateLimiter(tmp_path, per_minute=10, per_day=10)
    for _ in range(5):
        rl.acquire(block=False)
    assert rl.remaining_today() == 5


def test_per_day_cap_raises(tmp_path):
    rl = RateLimiter(tmp_path, per_minute=100, per_day=3)
    for _ in range(3):
        rl.acquire(block=False)
    with pytest.raises(RateLimitedError):
        rl.acquire(block=False)


def test_per_minute_cap_raises_when_non_blocking(tmp_path):
    rl = RateLimiter(tmp_path, per_minute=2, per_day=100)
    rl.acquire(block=False)
    rl.acquire(block=False)
    with pytest.raises(RateLimitedError):
        rl.acquire(block=False)


def test_state_persists_across_instances(tmp_path):
    rl1 = RateLimiter(tmp_path, per_minute=100, per_day=5)
    for _ in range(4):
        rl1.acquire(block=False)
    rl2 = RateLimiter(tmp_path, per_minute=100, per_day=5)
    assert rl2.remaining_today() == 1


def test_old_calls_pruned(tmp_path):
    rl = RateLimiter(tmp_path, per_minute=2, per_day=2)
    # Simulate a call that happened 25 hours ago.
    state = {"calls": [time.time() - 25 * 3600]}
    (tmp_path / "av_rate_limit.json").write_text(json.dumps(state))
    assert rl.remaining_today() == 2

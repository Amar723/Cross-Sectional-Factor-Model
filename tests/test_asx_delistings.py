"""Source-linked ASX delisting outcome and unknown-case sensitivity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from csfm.data.asx.delistings import sensitivity_frame, terminal_returns


def _prices() -> pd.DataFrame:
    days = pd.bdate_range("2019-04-29", "2019-07-31")
    rows = [{"date": date, "symbol": "LIVE", "adj_close": 10.0} for date in days]
    rows += [
        {"date": date, "symbol": "HSO", "adj_close": 2.0}
        for date in days[days <= pd.Timestamp("2019-05-24")]
    ]
    rows += [
        {"date": date, "symbol": "MYST", "adj_close": 5.0}
        for date in days[days <= pd.Timestamp("2019-05-20")]
    ]
    return pd.DataFrame(rows)


def test_known_asx_takeover_uses_shareholders_actual_cash_outcome(tmp_settings):
    master = pd.DataFrame(
        {
            "symbol": ["HSO", "MYST", "LIVE"],
            "name": ["Healthscope Ltd", "Mystery Ltd", "Live Ltd"],
            "isin": ["AU000000HSO1", None, None],
        }
    )
    returns, events = terminal_returns(_prices(), tmp_settings, master)
    assert np.isclose(returns["HSO"], 2.465 / 2.0 - 1.0)
    hso = next(event for event in events if event.symbol == "HSO")
    assert hso.reason == "acquisition" and hso.identified_outcome
    assert hso.source_url and "asx.com.au" in hso.source_url


def test_unknown_asx_delisting_uses_base_case_and_has_sensitivity_rows(tmp_settings):
    master = pd.DataFrame(
        {
            "symbol": ["HSO", "MYST", "LIVE"],
            "name": ["Healthscope Ltd", "Mystery Ltd", "Live Ltd"],
            "isin": ["AU000000HSO1", None, None],
        }
    )
    returns, events = terminal_returns(_prices(), tmp_settings, master)
    assert returns["MYST"] == tmp_settings.delistings.unknown_return
    sensitivity = sensitivity_frame(events, [-1.0, -0.30, 0.0])
    assert set(sensitivity.loc[sensitivity["symbol"] == "MYST", "assumed_return"]) == {
        -1.0,
        -0.30,
        0.0,
    }


def test_company_identity_check_prevents_reused_code_from_getting_old_takeover_terms(
    tmp_settings,
):
    master = pd.DataFrame(
        {
            "symbol": ["HSO", "MYST", "LIVE"],
            "name": ["Different Company Ltd", "Mystery Ltd", "Live Ltd"],
            "isin": ["AU9999999999", None, None],
        }
    )
    returns, events = terminal_returns(_prices(), tmp_settings, master)
    hso = next(event for event in events if event.symbol == "HSO")
    assert not hso.identified_outcome
    assert returns["HSO"] == tmp_settings.delistings.unknown_return

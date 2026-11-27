import numpy as np
import pytest

from src import energy, policy


def test_periodic():
    assert policy.periodic(10, 4).tolist() == [0, 4, 8]


def test_gated_debounce_start_period_end():
    m = np.array([0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool)
    fixes, starts = policy.gated(m, k_on=2, k_off=3, period_steps=3)
    # isolated 1 at index 1 is ignored; start at 4 (2nd moving in a row), period fix at 7, end at 11
    assert starts.tolist() == [4]
    assert fixes.tolist() == [4, 7, 11]


def test_episodes_and_score():
    m = np.array([0, 1, 1, 0, 0, 1, 1, 1], bool)
    assert policy.episodes(m) == [(1, 3), (5, 8)]
    s = policy.score([2, 0], m, step_s=1.0)
    assert s["episodes_with_fix"] == 1 and s["median_delay_s"] == 1.0
    assert s["fixes_while_still"] == 1


def test_energy_from_datasheet_values():
    assert energy.gnss_fix_j() == pytest.approx(3.0 * 10.1e-3 * 1.0)
    assert energy.uplink_j(12) > 20 * energy.uplink_j(7)  # SF12 airtime is ~24x SF7

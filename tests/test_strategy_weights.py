"""Rule weights in the combined forecast (steps/p2_validation.model_weights)."""
import numpy as np

from steps.p2_validation import STRATEGY_WEIGHTS, model_weights


def test_default_is_equal_weights():
    assert STRATEGY_WEIGHTS == {'EWMA_combined': 0.5, 'CARRY': 0.5}
    assert np.allclose(model_weights(['EWMA_combined', 'CARRY']), [0.5, 0.5])


def test_custom_split_follows_names():
    table = {'EWMA_combined': 0.6, 'CARRY': 0.4}
    assert np.allclose(model_weights(['EWMA_combined', 'CARRY'], table), [0.6, 0.4])
    assert np.allclose(model_weights(['CARRY', 'EWMA_combined'], table), [0.4, 0.6])


def test_without_carry_is_all_ewma():
    assert np.allclose(model_weights(['EWMA_combined']), [1.0])


def test_zero_weight_switches_rule_off():
    carry_only = {'EWMA_combined': 0.0, 'CARRY': 1.0}
    assert np.allclose(model_weights(['EWMA_combined', 'CARRY'], carry_only), [0.0, 1.0])
    # an instrument without carry has no active rule: all zeros (no combined forecast),
    # not a fall-back to equal weights
    assert np.allclose(model_weights(['EWMA_combined'], carry_only), [0.0])
    ewma_only = {'EWMA_combined': 1.0, 'CARRY': 0.0}
    assert np.allclose(model_weights(['EWMA_combined'], ewma_only), [1.0])


def test_unlisted_rule_gets_average_weight():
    w = model_weights(['EWMA_combined', 'CARRY', 'BREAKOUT'], {'EWMA_combined': 0.6, 'CARRY': 0.4})
    assert np.allclose(w, np.array([0.6, 0.4, 0.5]) / 1.5)
    assert np.allclose(model_weights(['A', 'B'], {}), [0.5, 0.5])

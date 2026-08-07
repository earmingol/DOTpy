import pandas as pd
import pytest

from dotpy.preprocessing import check_subtype_consistency


def _consistent_3level_obs():
    return pd.DataFrame({
        "major": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "meso": ["A1", "A1", "A2", "A2", "B1", "B1", "B2", "B2"],
        "fine": ["A1a", "A1b", "A2a", "A2b", "B1a", "B1b", "B2a", "B2b"],
    })


class TestCheckSubtypeConsistency:
    def test_consistent_two_level_passes(self):
        obs = _consistent_3level_obs().drop(columns="fine")
        check_subtype_consistency(obs, ["major", "meso"])  # no raise

    def test_inconsistent_two_level_raises(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B"],
            "subtype": ["S1", "S1", "S1", "S2"],  # S1 under both A and B
        })
        with pytest.raises(ValueError, match="Inconsistent hierarchy"):
            check_subtype_consistency(obs, ["major", "subtype"])

    def test_consistent_three_level_passes(self):
        obs = _consistent_3level_obs()
        check_subtype_consistency(obs, ["major", "meso", "fine"])  # no raise

    def test_three_level_pinpoints_offending_pair(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B"],
            "meso": ["M1", "M1", "M2", "M2"],  # major<->meso: consistent
            "fine": ["F1", "F1", "F1", "F2"],  # meso<->fine: F1 under M1 and M2
        })
        with pytest.raises(ValueError) as exc_info:
            check_subtype_consistency(obs, ["major", "meso", "fine"])
        msg = str(exc_info.value)
        assert "'meso'" in msg and "'fine'" in msg
        assert "'major'" not in msg

    def test_depth_limits_checked_levels(self):
        # Same data as test_three_level_pinpoints_offending_pair: the
        # meso<->fine pair is broken, but depth=2 should only check
        # major<->meso (which is fine), so this must not raise.
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B"],
            "meso": ["M1", "M1", "M2", "M2"],
            "fine": ["F1", "F1", "F1", "F2"],
        })
        check_subtype_consistency(obs, ["major", "meso", "fine"], depth=2)  # no raise

    def test_depth_none_checks_everything(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B"],
            "meso": ["M1", "M1", "M2", "M2"],
            "fine": ["F1", "F1", "F1", "F2"],
        })
        with pytest.raises(ValueError, match="Inconsistent hierarchy"):
            check_subtype_consistency(obs, ["major", "meso", "fine"], depth=None)

    @pytest.mark.parametrize("depth", [0, 1, 4])
    def test_depth_out_of_range_raises(self, depth):
        obs = _consistent_3level_obs()
        with pytest.raises(ValueError, match="depth"):
            check_subtype_consistency(obs, ["major", "meso", "fine"], depth=depth)

    def test_fewer_than_two_levels_raises(self):
        obs = _consistent_3level_obs()
        with pytest.raises(ValueError, match="at least 2"):
            check_subtype_consistency(obs, ["major"])

    def test_missing_column_raises(self):
        obs = pd.DataFrame({"major": ["A", "B"]})
        with pytest.raises(ValueError, match="not found in obs.columns"):
            check_subtype_consistency(obs, ["major", "subtype"])

    def test_nan_in_checked_column_raises(self):
        obs = pd.DataFrame({
            "major": ["A", "A", None, "B"],
            "subtype": ["A1", "A1", "S1", "B1"],
        })
        with pytest.raises(ValueError, match="missing \\(NaN\\)"):
            check_subtype_consistency(obs, ["major", "subtype"])

    def test_categorical_dtype_does_not_spuriously_flag_unused_categories(self):
        # observed=True must be used so unused categories in a Categorical
        # column don't get treated as phantom groups.
        obs = pd.DataFrame({
            "major": pd.Categorical(["A", "A", "B", "B"], categories=["A", "B", "C"]),
            "subtype": ["A1", "A1", "B1", "B2"],
        })
        check_subtype_consistency(obs, ["major", "subtype"])  # no raise

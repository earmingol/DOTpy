import numpy as np
import pytest

from dotpy.ds import toy_reference


class TestToyReference:
    def test_output_shapes_and_dtypes(self):
        X, major_types, subtypes = toy_reference(
            n_major_types=2, n_subtypes_per_major=3, n_cells_per_subtype=10,
            n_genes=50, random_state=0,
        )
        n_cells = 2 * 3 * 10
        assert X.shape == (n_cells, 50)
        assert major_types.shape == (n_cells,)
        assert subtypes.shape == (n_cells,)
        assert X.dtype == np.float64
        assert all(isinstance(v, str) for v in major_types)
        assert all(isinstance(v, str) for v in subtypes)

    def test_default_naming(self):
        _, major_types, subtypes = toy_reference(random_state=0)
        assert set(major_types) == {"Major0", "Major1"}
        assert set(subtypes) == {
            "Major0_Sub0", "Major0_Sub1", "Major0_Sub2",
            "Major1_Sub0", "Major1_Sub1", "Major1_Sub2",
        }

    def test_custom_naming(self):
        _, major_types, subtypes = toy_reference(
            n_major_types=2, n_subtypes_per_major=2,
            major_prefix="CT", subtype_prefix="State", name_sep=".",
            random_state=0,
        )
        assert set(major_types) == {"CT0", "CT1"}
        assert set(subtypes) == {"CT0.State0", "CT0.State1", "CT1.State0", "CT1.State1"}

    def test_subtype_names_globally_unique(self):
        _, _, subtypes = toy_reference(
            n_major_types=4, n_subtypes_per_major=5, n_genes=200, random_state=0
        )
        assert len(set(subtypes)) == 4 * 5

    def test_marker_structure_placement(self):
        # Small, hand-verifiable layout: major0=[0:3), sub00=[3:5), sub01=[5:7),
        # major1=[7:10), sub10=[10:12), sub11=[12:14), background=[14:20).
        # subtype_effect must clear the background's max (9) by more than
        # its min (1) undershoots it, i.e. > 8, or an elevated and an
        # unelevated gene can land on the same value (e.g. 1+8 == 9).
        X, major_types, subtypes = toy_reference(
            n_major_types=2, n_subtypes_per_major=2, n_cells_per_subtype=20,
            n_genes=20, n_major_markers=3, n_subtype_markers=2,
            major_effect=20.0, subtype_effect=15.0, random_state=0,
        )
        major0 = major_types == "Major0"
        major1 = major_types == "Major1"
        sub00 = subtypes == "Major0_Sub0"
        sub01 = subtypes == "Major0_Sub1"

        # Major0's marker block: elevated for all Major0 cells, not Major1's.
        assert (X[major0][:, 0:3] > 9).all()
        assert (X[major1][:, 0:3] <= 9).all()

        # Major0_Sub0's marker block: elevated only for its own cells, not
        # even for Major0_Sub1 (same major type, different subtype).
        assert (X[sub00][:, 3:5] > 9).all()
        assert (X[sub01][:, 3:5] <= 9).all()

        # Pure background genes: never elevated for anyone.
        assert (X[:, 14:20] <= 9).all()

    def test_custom_background_range(self):
        X, _, _ = toy_reference(
            n_major_types=1, n_subtypes_per_major=1, n_genes=50,
            n_major_markers=0, n_subtype_markers=0,
            background_range=(100, 105), random_state=0,
        )
        assert X.min() >= 100
        assert X.max() < 105

    @pytest.mark.parametrize("background_range", [(5, 5), (5, 1), (1, 2, 3)])
    def test_background_range_invalid_raises(self, background_range):
        with pytest.raises(ValueError, match="background_range"):
            toy_reference(background_range=background_range)

    def test_n_genes_too_small_raises(self):
        with pytest.raises(ValueError, match=r"n_genes=\d+ too small"):
            toy_reference(n_major_types=2, n_subtypes_per_major=3, n_genes=5)

    @pytest.mark.parametrize("param_name", ["major_prefix", "subtype_prefix", "name_sep"])
    def test_non_str_naming_param_raises(self, param_name):
        with pytest.raises(TypeError, match=param_name):
            toy_reference(**{param_name: 123})

    def test_name_sep_and_subtype_prefix_both_empty_raises(self):
        with pytest.raises(ValueError, match="cannot both be empty"):
            toy_reference(name_sep="", subtype_prefix="")

    @pytest.mark.parametrize("kwargs", [{"name_sep": "", "subtype_prefix": "S"}, {"name_sep": "-", "subtype_prefix": ""}])
    def test_single_empty_naming_param_ok(self, kwargs):
        toy_reference(random_state=0, **kwargs)  # no raise

    def test_reproducible_with_fixed_random_state(self):
        X1, major1, sub1 = toy_reference(random_state=42)
        X2, major2, sub2 = toy_reference(random_state=42)
        assert np.array_equal(X1, X2)
        assert list(major1) == list(major2)
        assert list(sub1) == list(sub2)

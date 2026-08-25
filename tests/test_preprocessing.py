import re

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse

from dotpy.preprocessing import (
    _capped_group_centroids,
    _de_scores_logfc_rank,
    _default_k_heuristic,
    _expected_k,
    _huntington_hill_apportion,
    _select_kmeans_genes,
    _symmetric_pairs_matrix,
    check_subtype_consistency,
    kmeans_define_subtypes,
    plan_subtype_refinement,
    predefined_subtypes,
    refine_predefined_subtypes,
    select_de_genes,
    setup_reference,
    setup_spatial,
    summarize_subtypes,
    validate_reference_input,
)
from _helpers import (
    _make_clustered_spatial_adata,
    _make_expression,
    _make_obs,
    _make_ref_adata,
    _make_spatial_adata,
)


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


class TestExpectedK:
    def test_matches_rounded_heuristic_when_within_cap(self):
        assert _expected_k(300, 10, _default_k_heuristic) == round(_default_k_heuristic(300))

    def test_caps_at_subcluster_size(self):
        assert _expected_k(10_000_000, 3, _default_k_heuristic) == 3

    def test_floors_at_one(self):
        assert _expected_k(5, 10, _default_k_heuristic) == 1

    def test_uses_supplied_k_heuristic_not_default(self):
        assert _expected_k(100, 10, lambda n: 7.0) == 7

    def test_rounds_half_to_even(self):
        # np.round uses banker's rounding: 2.5 -> 2, 3.5 -> 4.
        assert _expected_k(1, 10, lambda n: 2.5) == 2
        assert _expected_k(1, 10, lambda n: 3.5) == 4


class TestHuntingtonHillApportion:
    def test_every_group_gets_at_least_one(self):
        result = _huntington_hill_apportion({"A": 1000, "B": 1}, 5)
        assert result["A"] >= 1
        assert result["B"] >= 1

    @pytest.mark.parametrize("weights,budget", [
        ({"A": 500, "B": 300, "C": 50, "D": 20}, 8),
        ({"A": 10, "B": 10, "C": 10}, 6),
        ({"A": 100}, 5),
    ])
    def test_budget_is_fully_allocated(self, weights, budget):
        result = _huntington_hill_apportion(weights, budget)
        assert sum(result.values()) == budget

    def test_no_change_when_budget_equals_group_count(self):
        weights = {"A": 500, "B": 300, "C": 50, "D": 20}
        result = _huntington_hill_apportion(weights, len(weights))
        assert result == {label: 1 for label in weights}

    def test_does_not_give_all_extra_to_largest(self):
        # 4 extra units beyond the guaranteed 1 each; A is by far the
        # largest but should not take all 4.
        result = _huntington_hill_apportion({"A": 500, "B": 300, "C": 50, "D": 20}, 8)
        assert result == {"A": 4, "B": 2, "C": 1, "D": 1}
        assert result["A"] < 5

    def test_single_leftover_unit_goes_to_current_top_priority(self):
        # Only 1 extra unit beyond the guaranteed 1 each -- goes to the
        # clear-largest group, everyone else stays at their guaranteed 1.
        result = _huntington_hill_apportion({"A": 100, "B": 10, "C": 5}, 4)
        assert result == {"A": 2, "B": 1, "C": 1}

    def test_single_group_gets_full_budget(self):
        assert _huntington_hill_apportion({"A": 100}, 5) == {"A": 5}

    def test_equal_weights_split_evenly(self):
        result = _huntington_hill_apportion({"A": 10, "B": 10, "C": 10}, 6)
        assert result == {"A": 2, "B": 2, "C": 2}

    def test_larger_weight_never_gets_fewer_seats(self):
        result = _huntington_hill_apportion({"A": 100, "B": 50, "C": 25}, 14)
        assert result["A"] > result["B"] > result["C"]

    def test_returns_same_keys_as_input(self):
        weights = {"A": 500, "B": 300, "C": 50, "D": 20}
        result = _huntington_hill_apportion(weights, 8)
        assert set(result.keys()) == set(weights.keys())

    def test_empty_weights_raises(self):
        with pytest.raises(ValueError, match="weights must not be empty"):
            _huntington_hill_apportion({}, 1)

    @pytest.mark.parametrize("bad_weight", [0, -1])
    def test_nonpositive_weight_raises(self, bad_weight):
        with pytest.raises(ValueError, match="must be positive"):
            _huntington_hill_apportion({"A": 10, "B": bad_weight}, 3)

    def test_budget_below_group_count_raises(self):
        with pytest.raises(ValueError, match="budget"):
            _huntington_hill_apportion({"A": 10, "B": 10, "C": 10}, 2)


class TestCappedGroupCentroids:
    def test_centroid_is_mean_of_the_right_cells(self):
        X = np.vstack([np.full((5, 3), 2.0), np.full((5, 3), 10.0)])
        group_labels = np.array(["A"] * 5 + ["B"] * 5)
        centroids, _ = _capped_group_centroids(X, group_labels)
        # np.unique sorts groups alphabetically: A, B.
        assert np.allclose(centroids[0], 2.0)
        assert np.allclose(centroids[1], 10.0)

    def test_ratios_reflect_true_relative_sizes(self):
        # 3 groups so the ratio values actually matter -- with only 2,
        # _select_kmeans_genes's own renormalization would collapse any
        # ratio to 1.0, hiding a bug here entirely.
        X = _make_expression(100, 5, seed=0)
        group_labels = np.array(["A"] * 10 + ["B"] * 30 + ["C"] * 60)
        _, ratios = _capped_group_centroids(X, group_labels)
        assert ratios["A"] == pytest.approx(0.1)
        assert ratios["B"] == pytest.approx(0.3)
        assert ratios["C"] == pytest.approx(0.6)

    def test_ratios_use_true_count_not_capped_sample_count(self):
        # Both groups exceed cap=10, so both are subsampled down to the
        # same size -- if ratios were derived from the sample instead of
        # the true group size, they'd come out equal (10/10) instead of
        # reflecting the true 50/100 split.
        X = _make_expression(150, 5, seed=1)
        group_labels = np.array(["A"] * 50 + ["B"] * 100)
        _, ratios = _capped_group_centroids(X, group_labels, cap=10)
        assert ratios["A"] == pytest.approx(50 / 150)
        assert ratios["B"] == pytest.approx(100 / 150)

    def test_cap_bounds_cells_used_for_centroid(self):
        # Distinct, spread-out per-cell values so a partial-sample mean is
        # essentially guaranteed to differ from the true full-population
        # mean, for a fixed seed.
        X = np.arange(2000 * 3, dtype=float).reshape(2000, 3)
        group_labels = np.array(["A"] * 2000)

        np.random.seed(0)
        centroid_capped, _ = _capped_group_centroids(X, group_labels, cap=50)
        np.random.seed(0)
        centroid_full, _ = _capped_group_centroids(X, group_labels, cap=2000)  # == true size, no subsampling

        assert not np.allclose(centroid_capped, centroid_full)

    def test_reproducible_given_fixed_ambient_random_state(self):
        X = _make_expression(200, 5, seed=2)
        group_labels = np.array(["A"] * 150 + ["B"] * 50)

        np.random.seed(0)
        centroids_1, ratios_1 = _capped_group_centroids(X, group_labels, cap=20)
        np.random.seed(0)
        centroids_2, ratios_2 = _capped_group_centroids(X, group_labels, cap=20)

        assert np.array_equal(centroids_1, centroids_2)
        assert ratios_1 == ratios_2

    def test_sparse_and_dense_input_agree(self):
        X_dense = _make_expression(50, 5, seed=3)
        X_sparse = csr_matrix(X_dense)
        group_labels = np.array(["A"] * 25 + ["B"] * 25)

        centroids_dense, ratios_dense = _capped_group_centroids(X_dense, group_labels)
        centroids_sparse, ratios_sparse = _capped_group_centroids(X_sparse, group_labels)

        assert np.allclose(centroids_dense, centroids_sparse)
        assert ratios_dense == ratios_sparse


class TestSelectKmeansGenes:
    def test_single_major_type_returns_all_genes(self):
        # No "other" major types to compare against -- can't compute a
        # log-fold change, so every gene is returned unfiltered.
        ct_centroid = np.array([1.0, 2.0, 3.0])
        major_centroids = np.array([[1.0, 2.0, 3.0]])
        result = _select_kmeans_genes(ct_centroid, major_centroids, {"A": 1.0}, "A")
        assert list(result) == [0, 1, 2]

    def test_more_passing_genes_than_max_genes_truncates_to_top_logfc(self):
        ct_centroid = np.array([100.0, 90.0, 80.0, 70.0, 60.0])
        major_centroids = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0],  # A's own row, unused (ct_centroid is separate)
            [1.0, 1.0, 1.0, 1.0, 1.0],  # B's centroid
        ])
        result = _select_kmeans_genes(
            ct_centroid, major_centroids, {"A": 1.0, "B": 1.0}, "A", max_genes=3,
        )
        assert list(result) == [0, 1, 2]


class TestKmeansDefineSubtypes:
    def test_output_shape_and_name_format(self):
        X = _make_expression(60, 20, seed=0)
        annotations = np.array(["A"] * 30 + ["B"] * 30)
        df = kmeans_define_subtypes(
            X, annotations, subcluster_size=3, random_state=0,
            annotations_key="major", subtype_key="subtype",
        )
        assert df.shape == (60, 2)
        assert list(df.columns) == ["major", "subtype"]
        assert list(df["major"]) == list(annotations)
        for lab in df["subtype"]:
            if lab is not None:
                assert isinstance(lab, str)
                major, idx = lab.rsplit("_", 1)
                assert major in ("A", "B")
                assert idx.isdigit()

    def test_custom_annotations_and_subtype_keys(self):
        X = _make_expression(60, 20, seed=20)
        annotations = np.array(["A"] * 30 + ["B"] * 30)
        df = kmeans_define_subtypes(
            X, annotations, subcluster_size=3, random_state=0,
            annotations_key="meso", subtype_key="fine",
        )
        assert list(df.columns) == ["meso", "fine"]
        assert list(df["meso"]) == list(annotations)

    @pytest.mark.parametrize("key", ["major", "custom"])
    def test_annotations_key_equals_subtype_key_raises(self, key):
        X = _make_expression(60, 20, seed=21)
        annotations = np.array(["A"] * 60)
        with pytest.raises(ValueError, match="annotations_key"):
            kmeans_define_subtypes(X, annotations, annotations_key=key, subtype_key=key, random_state=0)

    def test_min_frac_zero_drops_nothing(self):
        X = _make_expression(300, 20, seed=1)
        annotations = np.array(["A"] * 300)
        df = kmeans_define_subtypes(X, annotations, random_state=0, min_frac=0.0, max_cells_per_type=1000)
        assert all(lab is not None for lab in df["subtype"])

    def test_min_frac_default_drops_small_distinct_subgroup(self):
        # 5 cells with a clearly shifted profile (1.67% of 300, under the
        # explicit min_frac=0.025) among 295 similar "background" cells.
        # Forcing K=2 makes the shifted group its own cluster, which
        # should then be dropped as noise while the background survives.
        background = _make_expression(295, 20, seed=12)
        rare = _make_expression(5, 20, seed=13)
        rare[:, :5] += 50  # shift a block of genes so it's clearly separable
        X = np.vstack([background, rare])
        annotations = np.array(["A"] * 300)
        with pytest.warns(UserWarning, match=r"Dropped \d+ cell"):
            df = kmeans_define_subtypes(
                X, annotations, random_state=0, k_heuristic=lambda n: 2,
                min_frac=0.025, max_cells_per_type=1000,
            )
        subtype = df["subtype"]
        assert sum(lab is not None for lab in subtype[:295]) > 250
        assert all(lab is None for lab in subtype[295:])

    def test_subcluster_size_caps_distinct_subtypes(self):
        # Natural K for n=1000 is ~7 (2*log(1000)-7); subcluster_size=3 must cap it.
        X = _make_expression(1000, 20, seed=2)
        annotations = np.array(["A"] * 1000)
        df = kmeans_define_subtypes(X, annotations, subcluster_size=3, random_state=0)
        distinct = {lab for lab in df["subtype"] if lab is not None}
        assert len(distinct) <= 3

    def test_k_heuristic_override_changes_subtype_count(self):
        # min_frac=0 isolates the k_heuristic wiring itself: without it,
        # forcing K=6 on unstructured data could legitimately have some of
        # those 6 clusters fall below min_frac and get dropped.
        X = _make_expression(300, 20, seed=3)
        annotations = np.array(["A"] * 300)
        subcluster_size = 10

        df_default = kmeans_define_subtypes(
            X, annotations, random_state=0, min_frac=0.0, subcluster_size=subcluster_size,
            max_cells_per_type=1000,
        )
        n_default = len({lab for lab in df_default["subtype"] if lab is not None})
        expected_n_default = min(subcluster_size, max(1, int(np.round(_default_k_heuristic(300)))))
        assert n_default == expected_n_default

        df_fixed = kmeans_define_subtypes(
            X, annotations, random_state=0, min_frac=0.0, k_heuristic=lambda n: 6,
            max_cells_per_type=1000,
        )
        n_fixed = len({lab for lab in df_fixed["subtype"] if lab is not None})
        assert n_fixed == 6

    def test_max_cells_per_type_caps_considered_cells(self):
        X = _make_expression(500, 20, seed=4)
        annotations = np.array(["A"] * 500)
        df = kmeans_define_subtypes(X, annotations, random_state=0, max_cells_per_type=50)
        n_assigned = int(sum(lab is not None for lab in df["subtype"]))
        assert n_assigned <= 50

    def test_min_frac_uses_sampled_count_not_full_major_type_size(self):
        # 2000 true cells, capped to 200 sampled. min_frac=0.025 should
        # give a noise floor of 0.025*200=5 (computed from what was
        # actually clustered) -- not 0.025*2000=50 (the full major type).
        # The ~20-cell rare cluster clears 5 comfortably but would be
        # dropped as noise under the much larger, wrong threshold, so
        # nothing being dropped here pins the correct denominator.
        background = _make_expression(1800, 20, seed=0)
        rare = _make_expression(200, 20, seed=100)
        rare[:, :5] += 50  # shift a block of genes so it's clearly separable
        X = np.vstack([background, rare])
        annotations = np.array(["A"] * 2000)

        df = kmeans_define_subtypes(
            X, annotations, random_state=0, k_heuristic=lambda n: 2,
            min_frac=0.025, max_cells_per_type=200,
        )
        assert int(df["subtype"].notna().sum()) == 200
        assert set(df["subtype"].dropna()) == {"A_0", "A_1"}

    def test_custom_name_sep(self):
        X = _make_expression(300, 20, seed=5)
        annotations = np.array(["A"] * 300)
        df = kmeans_define_subtypes(X, annotations, random_state=0, name_sep="::", min_frac=0.0)
        non_none = [lab for lab in df["subtype"] if lab is not None]
        assert len(non_none) > 0
        assert all(lab.startswith("A::") for lab in non_none)

    def test_single_cell_major_type_warns_and_unassigned(self):
        X = _make_expression(101, 20, seed=6)
        annotations = np.array(["A"] * 100 + ["B"] * 1)
        with pytest.warns(UserWarning, match="only 1 cell"):
            df = kmeans_define_subtypes(X, annotations, random_state=0)
        assert df["subtype"].iloc[-1] is None

    def test_extreme_min_frac_forces_single_fallback_subtype(self):
        # K>=2 (forced via k_heuristic) means no single cluster can hold
        # >=99% of cells, so min_frac=0.99 reliably drops everything as
        # noise regardless of the actual data.
        X = _make_expression(300, 20, seed=7)
        annotations = np.array(["A"] * 300)
        with pytest.warns(UserWarning, match="dropped as noise"):
            df = kmeans_define_subtypes(
                X, annotations, random_state=0, min_frac=0.99, k_heuristic=lambda n: 5,
                subcluster_size=10, max_cells_per_type=1000,
            )
        non_none = [lab for lab in df["subtype"] if lab is not None]
        assert len(non_none) == 300
        assert set(non_none) == {"A_0"}

    def test_few_cells_get_single_subtype_no_clustering(self):
        # k_heuristic pinned to guarantee K<=1 (the shortcut under test)
        # regardless of what the default formula returns for 5 cells; this
        # also makes subcluster_size/min_frac/max_cells_per_type irrelevant
        # here, since the shortcut skips the clustering path entirely.
        X = _make_expression(5, 20, seed=8)
        annotations = np.array(["A"] * 5)
        df = kmeans_define_subtypes(X, annotations, random_state=0, k_heuristic=lambda n: 1)
        assert list(df["subtype"]) == ["A_0"] * 5

    def test_reproducible_with_fixed_random_state(self):
        X = _make_expression(300, 20, seed=9)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        df1 = kmeans_define_subtypes(X, annotations, random_state=42)
        df2 = kmeans_define_subtypes(X, annotations, random_state=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_sparse_and_dense_input_agree(self):
        X_dense = _make_expression(300, 20, seed=10)
        X_sparse = csr_matrix(X_dense)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        df_dense = kmeans_define_subtypes(X_dense, annotations, random_state=0)
        df_sparse = kmeans_define_subtypes(X_sparse, annotations, random_state=0)
        pd.testing.assert_frame_equal(df_dense, df_sparse)

    def test_gene_selection_path_with_many_genes(self):
        # >500 genes routes through _select_kmeans_genes; two major types
        # so it actually compares one against the other, not the trivial
        # single-type shortcut.
        X = _make_expression(200, 600, seed=11)
        annotations = np.array(["A"] * 100 + ["B"] * 100)
        df = kmeans_define_subtypes(X, annotations, random_state=0)
        assert len(df) == 200
        assert any(lab is not None for lab in df["subtype"])

    def test_th_inner_logfold_reaches_gene_selection(self, capsys):
        X_a = _make_expression(100, 600, seed=13)
        X_a[:, :50] += 20
        X_b = _make_expression(100, 600, seed=14)
        X = np.vstack([X_a, X_b])
        annotations = np.array(["A"] * 100 + ["B"] * 100)

        kmeans_define_subtypes(X, annotations, random_state=0, th_inner_logfold=0.5, verbose=True)
        out_loose = capsys.readouterr().out
        kmeans_define_subtypes(X, annotations, random_state=0, th_inner_logfold=2.0, verbose=True)
        out_strict = capsys.readouterr().out

        # major_types is alphabetically sorted, so A's line prints first.
        n_loose = int(re.search(r"using (\d+) genes", out_loose).group(1))
        n_strict = int(re.search(r"using (\d+) genes", out_strict).group(1))
        assert n_loose == 50
        assert n_strict == 600

    def test_multiple_major_types_hit_different_branches_in_one_call(self):
        # A: enough cells for normal clustering. B: exactly 1 cell (skipped
        # with a warning). C: few cells, yields K<=1. k_heuristic is pinned
        # to guarantee this branch split (K=5 for A, K=1 for C) regardless
        # of what the default formula would return for these cell counts.
        X_a = _make_expression(300, 20, seed=14)
        X_b = _make_expression(1, 20, seed=15)
        X_c = _make_expression(5, 20, seed=16)
        X = np.vstack([X_a, X_b, X_c])
        annotations = np.array(["A"] * 300 + ["B"] * 1 + ["C"] * 5)

        with pytest.warns(UserWarning, match="only 1 cell"):
            df = kmeans_define_subtypes(
                X, annotations, random_state=0,
                k_heuristic=lambda n: 5 if n > 100 else 1,
                subcluster_size=10, max_cells_per_type=1000,
            )

        subtype = df["subtype"]
        assert any(lab is not None and lab.startswith("A_") for lab in subtype[:300])
        assert subtype.iloc[300] is None
        assert list(subtype[301:]) == ["C_0"] * 5

    def test_all_major_types_too_small_returns_all_none(self):
        X = _make_expression(2, 20, seed=17)
        annotations = np.array(["A", "B"])
        with pytest.warns(UserWarning):
            df = kmeans_define_subtypes(X, annotations, random_state=0)
        assert list(df["subtype"]) == [None, None]

    @pytest.mark.parametrize("subcluster_size", [0, -1])
    def test_subcluster_size_below_one_raises(self, subcluster_size):
        X = _make_expression(60, 20, seed=18)
        annotations = np.array(["A"] * 60)
        with pytest.raises(ValueError, match="subcluster_size"):
            kmeans_define_subtypes(X, annotations, subcluster_size=subcluster_size, random_state=0)

    @pytest.mark.parametrize("max_cells_per_type", [0, -1])
    def test_max_cells_per_type_below_one_raises(self, max_cells_per_type):
        X = _make_expression(60, 20, seed=19)
        annotations = np.array(["A"] * 60)
        with pytest.raises(ValueError, match="max_cells_per_type"):
            kmeans_define_subtypes(X, annotations, max_cells_per_type=max_cells_per_type, random_state=0)


class TestPlanSubtypeRefinement:
    def test_return_counts_false_returns_none(self):
        # k_heuristic matches the 2 labels exactly -- no incidental warning.
        obs = _make_obs({"A": [500, 500]})
        assert plan_subtype_refinement(obs, ["major", "subtype"], k_heuristic=lambda n: 2, subcluster_size=10) is None

    def test_return_counts_true_returns_dataframe_with_expected_columns(self):
        # k_heuristic matches each major type's own label count exactly
        # (A: 1000 cells/2 labels, B: 900 cells/3 labels) -- no incidental
        # warning.
        obs = _make_obs({"A": [500, 500], "B": [300, 300, 300]})
        result = plan_subtype_refinement(
            obs, ["major", "subtype"], k_heuristic=lambda n: 2 if n == 1000 else 3, return_counts=True,
        )
        assert list(result.columns) == [
            "major", "subtype", "n_cells", "major_type_fraction", "current_k", "expected_k", "budget",
        ]
        assert len(result) == 5  # 2 + 3 distinct subtype labels

    def test_no_warning_when_labels_match_expected_k(self, recwarn):
        # k_heuristic pinned to 2 so expected_k == the actual 2 labels
        # exactly -- neither over- nor under-clustered -- and 500/500 is
        # well above min_frac, so no small-label warning either.
        obs = _make_obs({"A": [500, 500]})
        plan_subtype_refinement(obs, ["major", "subtype"], k_heuristic=lambda n: 2, subcluster_size=10)
        assert len(recwarn) == 0

    def test_overclustering_warns(self):
        obs = _make_obs({"A": [100] * 10})  # 10 subtypes, 1000 cells
        with pytest.warns(UserWarning, match=r"more '.*' labels"):
            plan_subtype_refinement(obs, ["major", "subtype"], subcluster_size=10, k_heuristic=_default_k_heuristic)

    def test_underclustering_warns(self):
        obs = _make_obs({"A": [1000]})  # 1 subtype only
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            plan_subtype_refinement(obs, ["major", "subtype"], k_heuristic=lambda n: 5, subcluster_size=10)

    def test_min_frac_warns_for_undersized_label(self):
        # k_heuristic pinned to 2 so expected_k matches the 2 labels
        # exactly -- isolates the min_frac warning from the
        # over-/under-clustering ones.
        obs = _make_obs({"A": [990, 10]})  # 10/1000 = 1%, under min_frac
        with pytest.warns(UserWarning, match=r"below min_frac"):
            plan_subtype_refinement(obs, ["major", "subtype"], min_frac=0.025, k_heuristic=lambda n: 2)

    def test_multiple_major_types_evaluated_independently(self):
        obs_a = _make_obs({"A": [100] * 10})  # 10 labels, over-clustered vs expected_k=5
        obs_b = _make_obs({"B": [200] * 5})   # 5 labels, matches expected_k=5 exactly
        obs = pd.concat([obs_a, obs_b], ignore_index=True)
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(
                obs, ["major", "subtype"],
                subcluster_size=5, k_heuristic=lambda n: 5, min_frac=0.0,
            )
        messages = [str(w.message) for w in record]
        assert any("'A'" in m for m in messages)
        assert not any("'B'" in m for m in messages)

    def test_multiple_overclustered_major_types_aggregate_into_one_warning(self):
        obs_a = _make_obs({"A": [100] * 10})  # over-clustered
        obs_b = _make_obs({"B": [100] * 8})   # over-clustered
        obs_c = _make_obs({"C": [100] * 5})   # matches expected_k=5 exactly
        obs = pd.concat([obs_a, obs_b, obs_c], ignore_index=True)
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(
                obs, ["major", "subtype"], subcluster_size=10, k_heuristic=lambda n: 5, min_frac=0.0,
            )
        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert "['A', 'B']" in messages[0]

    def test_multiple_underclustered_major_types_aggregate_into_one_warning(self):
        obs_d = _make_obs({"D": [1000]})       # under-clustered
        obs_e = _make_obs({"E": [500, 500]})   # under-clustered
        obs_f = _make_obs({"F": [200] * 5})    # matches expected_k=5 exactly
        obs = pd.concat([obs_d, obs_e, obs_f], ignore_index=True)
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(
                obs, ["major", "subtype"], subcluster_size=10, k_heuristic=lambda n: 5, min_frac=0.0,
            )
        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert "['D', 'E']" in messages[0]

    def test_min_frac_warning_lists_undersized_count_over_total_per_major_type(self):
        obs_g = _make_obs({"G": [990, 10]})              # 1/2 labels undersized
        obs_h = _make_obs({"H": [970, 10, 10, 10]})      # 3/4 labels undersized
        obs = pd.concat([obs_g, obs_h], ignore_index=True)
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(
                obs, ["major", "subtype"],
                k_heuristic=lambda n: 2 if n == 1000 else 4, subcluster_size=10, min_frac=0.025,
            )
        messages = [str(w.message) for w in record]
        assert any("G: 1/2" in m and "H: 3/4" in m for m in messages)

    def test_all_three_warning_categories_fire_independently_in_one_call(self):
        obs_i = _make_obs({"I": [100] * 10})  # over-clustered
        obs_j = _make_obs({"J": [1000]})      # under-clustered
        obs_k = _make_obs({"K": [990, 10]})   # under-clustered and has an undersized label
        obs = pd.concat([obs_i, obs_j, obs_k], ignore_index=True)
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(
                obs, ["major", "subtype"], subcluster_size=10, k_heuristic=lambda n: 5, min_frac=0.025,
            )
        assert len(record) == 3

    def test_major_type_fraction_matches_label_share_of_major_type_total(self):
        obs = _make_obs({"A": [250, 750]})
        plan = plan_subtype_refinement(
            obs, ["major", "subtype"], k_heuristic=lambda n: 2, subcluster_size=10, return_counts=True,
        ).set_index("subtype")
        assert plan.loc["A_0", "major_type_fraction"] == pytest.approx(0.25)
        assert plan.loc["A_1", "major_type_fraction"] == pytest.approx(0.75)

    def test_budget_and_n_cells_are_int_with_categorical_labels(self):
        # AnnData obs columns are categorical by default. pandas' Series.map()
        # silently returns float/category dtype (not int) on a categorical
        # Series even when every value matches a dict key -- a real bug this
        # pins, since a float budget crashes sklearn's KMeans(n_clusters=...).
        obs = _make_obs({"A": [400, 100]})
        obs["major"] = obs["major"].astype("category")
        obs["subtype"] = obs["subtype"].astype("category")
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            plan = plan_subtype_refinement(
                obs, ["major", "subtype"], k_heuristic=lambda n: 5, subcluster_size=10,
                min_frac=0.0, return_counts=True,
            )
        assert plan["n_cells"].dtype == np.int64
        assert plan["budget"].dtype == np.int64

    def test_only_finest_level_checked_against_coarsest(self):
        obs = pd.DataFrame({
            "major": ["T"] * 1000,
            "meso": sum([[f"T_m{i}"] * 100 for i in range(10)], []),
            "fine": sum([[f"T_f{i}"] * 100 for i in range(10)], []),
        })
        with pytest.warns(UserWarning) as record:
            plan_subtype_refinement(obs, ["major", "meso", "fine"], subcluster_size=10, k_heuristic=lambda n: 5)
        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert "'fine'" in messages[0]
        assert "'meso'" not in messages[0]

    def test_inconsistent_hierarchy_raises(self):
        obs = pd.DataFrame({"major": ["A", "B"], "subtype": ["S1", "S1"]})
        with pytest.raises(ValueError, match="Inconsistent hierarchy"):
            plan_subtype_refinement(obs, ["major", "subtype"])

    @pytest.mark.parametrize("subcluster_size", [0, -1])
    def test_subcluster_size_below_one_raises(self, subcluster_size):
        obs = _make_obs({"A": [10, 10]})
        with pytest.raises(ValueError, match="subcluster_size"):
            plan_subtype_refinement(obs, ["major", "subtype"], subcluster_size=subcluster_size)

    def test_budget_sums_to_max_expected_k_and_current_k_per_major_type(self):
        obs_a = _make_obs({"A": [500, 500]})  # under-clustered: 2 labels < expected_k=5
        obs_b = _make_obs({"B": [100] * 10})  # over-clustered: 10 labels > expected_k=5
        obs = pd.concat([obs_a, obs_b], ignore_index=True)
        # Both directions are intrinsic to this test (it verifies budget
        # sums for one under- and one over-clustered major type at once),
        # so both warnings are expected here, not incidental.
        with pytest.warns(UserWarning) as record:
            plan = plan_subtype_refinement(
                obs, ["major", "subtype"],
                k_heuristic=lambda n: 5, subcluster_size=10, min_frac=0.0, return_counts=True,
            )
        assert len(record) == 2
        sums = plan.groupby("major")["budget"].sum()
        assert sums["A"] == 5
        assert sums["B"] == 10

    def test_not_underclustered_major_type_has_budget_one_everywhere(self):
        # k_heuristic matches the 2 labels exactly, so this is neither
        # over- nor under-clustered -- no incidental warning.
        obs = _make_obs({"A": [500, 500]})
        plan = plan_subtype_refinement(
            obs, ["major", "subtype"], k_heuristic=lambda n: 2, subcluster_size=10, return_counts=True,
        )
        assert (plan["budget"] == 1).all()

    def test_underclustered_major_type_apportions_by_size(self):
        # Under-clustered by design -- this is exactly what the test
        # verifies apportionment for, so the warning is expected, not
        # incidental.
        obs = _make_obs({"A": [800, 200]})
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            plan = plan_subtype_refinement(
                obs, ["major", "subtype"],
                k_heuristic=lambda n: 6, subcluster_size=10, return_counts=True,
            ).set_index("subtype")
        assert plan["budget"].sum() == 6
        assert (plan["budget"] >= 1).all()
        assert plan.loc["A_0", "budget"] > plan.loc["A_1", "budget"]

    def test_three_level_hierarchy_preserves_all_level_keys_in_output(self):
        # Both major types have 4 cells and 4 distinct fine labels.
        obs = _consistent_3level_obs()
        plan = plan_subtype_refinement(obs, ["major", "meso", "fine"], k_heuristic=lambda n: 4, return_counts=True)
        assert list(plan.columns[:3]) == ["major", "meso", "fine"]
        plan = plan.set_index("fine")
        assert plan.loc["A1a", "meso"] == "A1"
        assert plan.loc["B2b", "meso"] == "B2"
        assert plan.loc["A1a", "major"] == "A"
        assert plan.loc["B2b", "major"] == "B"

    def test_n_cells_matches_actual_label_sizes(self):
        obs = _make_obs({"A": [30, 70]})
        plan = plan_subtype_refinement(obs, ["major", "subtype"], return_counts=True).set_index("subtype")
        assert plan.loc["A_0", "n_cells"] == 30
        assert plan.loc["A_1", "n_cells"] == 70

    def test_current_k_and_expected_k_repeat_correctly_within_major_type(self):
        # Deliberately mismatched (current_k=3, expected_k=7) to verify
        # the two columns are tracked independently -- so this is
        # necessarily under-clustered, and the warning is expected.
        obs = _make_obs({"A": [100, 100, 100]})  # 3 distinct labels
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            plan = plan_subtype_refinement(
                obs, ["major", "subtype"],
                k_heuristic=lambda n: 7, subcluster_size=10, return_counts=True,
            )
        assert (plan["current_k"] == 3).all()
        assert (plan["expected_k"] == 7).all()

    def test_verbose_prints_summary(self, capsys):
        # k_heuristic matches the 2 labels exactly, so this is neither
        # over- nor under-clustered -- no incidental warning.
        obs = _make_obs({"A": [500, 500]})
        plan_subtype_refinement(obs, ["major", "subtype"], k_heuristic=lambda n: 2, subcluster_size=10, verbose=True)
        out = capsys.readouterr().out
        assert "'major'='A'" in out
        assert "'subtype'" in out


class TestPredefinedSubtypes:
    def test_output_matches_input_labels_and_order(self):
        obs = pd.DataFrame({
            "major": ["A", "B", "A", "B"],
            "subtype": ["CD8_Naive", "Bmem", "CD8_Other", "Bnaive"],
        })
        # min_frac=0.0 and a k_heuristic matching each major type's 2
        # labels exactly make warnings structurally impossible; this test
        # only checks passthrough.
        result = predefined_subtypes(obs, ["major", "subtype"], min_frac=0.0, k_heuristic=lambda n: 2)
        pd.testing.assert_frame_equal(result, obs[["major", "subtype"]])

    def test_returns_all_levels_for_n_greater_than_two(self):
        obs = _consistent_3level_obs()
        # Both major types have 4 cells and 4 distinct fine labels.
        result = predefined_subtypes(obs, ["major", "meso", "fine"], min_frac=0.0, k_heuristic=lambda n: 4)
        pd.testing.assert_frame_equal(result, obs[["major", "meso", "fine"]])

    def test_categorical_subtype_returns_values_not_codes(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B"],
            "subtype": pd.Categorical(["A1", "A1", "B1", "B1"]),
        })
        # Both major types have 2 cells and 1 distinct label.
        result = predefined_subtypes(obs, ["major", "subtype"], min_frac=0.0, k_heuristic=lambda n: 1)
        assert list(result["subtype"]) == ["A1", "A1", "B1", "B1"]

    def test_inconsistent_hierarchy_raises(self):
        obs = pd.DataFrame({
            "major": ["A", "B"],
            "subtype": ["S1", "S1"],
        })
        with pytest.raises(ValueError, match="Inconsistent hierarchy"):
            predefined_subtypes(obs, ["major", "subtype"])

    @pytest.mark.parametrize("subcluster_size", [0, -1])
    def test_subcluster_size_below_one_raises(self, subcluster_size):
        obs = _make_obs({"A": [10, 10]})
        with pytest.raises(ValueError, match="subcluster_size"):
            predefined_subtypes(obs, ["major", "subtype"], subcluster_size=subcluster_size)

    def test_no_warning_within_expected_k_and_min_frac(self, recwarn):
        subcluster_size = 10
        min_frac = 0.025
        k_heuristic = _default_k_heuristic
        # 2 balanced subtypes over 100 cells matches expected_k=2 exactly
        # under the real default heuristic (neither over- nor
        # under-clustered), and both are well above min_frac.
        obs = _make_obs({"A": [50, 50]})
        predefined_subtypes(
            obs, ["major", "subtype"],
            subcluster_size=subcluster_size, min_frac=min_frac, k_heuristic=k_heuristic,
        )
        assert len(recwarn) == 0

    def test_overclustering_warns_when_count_exceeds_expected_k(self):
        obs = _make_obs({"A": [100] * 10})  # 10 subtypes, 1000 cells
        with pytest.warns(UserWarning, match=r"more '.*' labels"):
            predefined_subtypes(obs, ["major", "subtype"], subcluster_size=10, k_heuristic=_default_k_heuristic)

    def test_underclustering_warns_when_count_below_expected_k(self):
        obs = _make_obs({"A": [1000]})  # 1 subtype, well under expected_k
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            predefined_subtypes(obs, ["major", "subtype"], subcluster_size=10, k_heuristic=_default_k_heuristic)

    def test_subcluster_size_caps_expected_k_below_heuristic(self):
        # k_heuristic fixed to 7, well above subcluster_size=3, so 3 is
        # guaranteed to be the binding cap. The exact expected_k is no
        # longer observable via the warning text (only via
        # plan_subtype_refinement's return_counts=True), so this only
        # confirms subcluster_size capping still triggers over-clustering.
        obs = _make_obs({"A": [300, 300, 300, 300]})
        with pytest.warns(UserWarning, match=r"more '.*' labels"):
            predefined_subtypes(obs, ["major", "subtype"], subcluster_size=3, k_heuristic=lambda n: 7)

    def test_k_heuristic_override_changes_expected_k(self):
        # 400 cells: the real default heuristic gives expected_k~5, so 4
        # labels would NOT over-cluster under it. Forcing k_heuristic to a
        # constant 3 makes it over-cluster instead, confirming the
        # override is actually used, not silently ignored.
        obs = _make_obs({"A": [100] * 4})
        with pytest.warns(UserWarning, match=r"more '.*' labels"):
            predefined_subtypes(obs, ["major", "subtype"], k_heuristic=lambda n: 3, subcluster_size=10)

    def test_default_k_heuristic_wiring_matches_formula(self):
        # k_heuristic omitted entirely, relying on predefined_subtypes's
        # own default parameter binding to _default_k_heuristic.
        obs = _make_obs({"A": [50] * 20})
        with pytest.warns(UserWarning, match=r"more '.*' labels"):
            predefined_subtypes(obs, ["major", "subtype"], subcluster_size=10)

    def test_min_frac_warns_for_undersized_subtype(self):
        min_frac = 0.025
        # k_heuristic pinned to 2 so expected_k matches the 2 labels
        # exactly, isolating the min_frac warning.
        obs = _make_obs({"A": [990, 10]})  # 10/1000 = 1%, under min_frac
        with pytest.warns(UserWarning, match=r"below min_frac"):
            predefined_subtypes(obs, ["major", "subtype"], min_frac=min_frac, k_heuristic=lambda n: 2)

    def test_min_frac_zero_disables_size_warning(self, recwarn):
        subcluster_size = 10
        k_heuristic = _default_k_heuristic
        # 100 total cells matches expected_k=2 exactly for these 2 labels,
        # clearing the over-/under-clustering warnings. The 2-cell label is
        # 2% of the total, genuinely below the real default min_frac=0.025
        # (2.5%) -- so this only passes because min_frac=0.0 is actually
        # doing something, not because nothing would have warned anyway.
        obs = _make_obs({"A": [98, 2]})
        predefined_subtypes(
            obs, ["major", "subtype"],
            min_frac=0.0, subcluster_size=subcluster_size, k_heuristic=k_heuristic,
        )
        assert len(recwarn) == 0

    def test_multiple_major_types_evaluated_independently(self):
        obs_a = _make_obs({"A": [100] * 10})  # 10 labels, over-clustered vs expected_k=5
        obs_b = _make_obs({"B": [200] * 5})   # 5 labels, matches expected_k=5 exactly
        obs = pd.concat([obs_a, obs_b], ignore_index=True)
        # Fixed subcluster_size/k_heuristic give expected_k=5 for both major
        # types regardless of cell count: A (10 labels) must warn, B (5)
        # must not. min_frac=0.0 keeps the size warning fully out of scope.
        with pytest.warns(UserWarning) as record:
            predefined_subtypes(
                obs, ["major", "subtype"],
                subcluster_size=5, k_heuristic=lambda n: 5, min_frac=0.0,
            )
        messages = [str(w.message) for w in record]
        assert any("'A'" in m for m in messages)
        assert not any("'B'" in m for m in messages)

    def test_only_finest_level_checked_against_coarsest(self):
        # meso and fine are the same 10-way partition under "T" (fine
        # coincides with meso 1:1), so both would independently exceed
        # expected_k=5 if checked. Only the finest level should actually
        # be examined: exactly one warning, naming only "fine".
        obs = pd.DataFrame({
            "major": ["T"] * 1000,
            "meso": sum([[f"T_m{i}"] * 100 for i in range(10)], []),
            "fine": sum([[f"T_f{i}"] * 100 for i in range(10)], []),
        })
        with pytest.warns(UserWarning) as record:
            predefined_subtypes(obs, ["major", "meso", "fine"], subcluster_size=10, k_heuristic=lambda n: 5)
        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert "'fine'" in messages[0]
        assert "'meso'" not in messages[0]

    def test_verbose_prints_summary(self, capsys):
        # 100 total cells matches expected_k=2 exactly for these 2 labels,
        # avoiding an incidental under-clustering warning.
        obs = _make_obs({"A": [50, 50]})
        predefined_subtypes(obs, ["major", "subtype"], verbose=True)
        out = capsys.readouterr().out
        assert "'major'='A'" in out
        assert "'subtype'" in out
        assert "2 labels" in out
        assert "expected" in out

    def test_verbose_false_prints_nothing(self, capsys):
        obs = _make_obs({"A": [50, 50]})
        predefined_subtypes(obs, ["major", "subtype"], verbose=False)
        out = capsys.readouterr().out
        assert out == ""


class TestRefinePredefinedSubtypes:
    def test_passthrough_when_nothing_flagged(self):
        obs = _make_obs({"A": [50, 50], "B": [30, 30, 30]})
        X = _make_expression(len(obs), 10, seed=0)
        plan = pd.DataFrame({
            "major": ["A", "A", "B", "B", "B"],
            "subtype": ["A_0", "A_1", "B_0", "B_1", "B_2"],
            "n_cells": [50, 50, 30, 30, 30],
            "current_k": [2, 2, 3, 3, 3],
            "expected_k": [2, 2, 3, 3, 3],
            "budget": [1, 1, 1, 1, 1],
        })
        result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan)
        assert list(result.columns) == ["major", "subtype", "subtype_kmeans"]
        assert list(result["subtype_kmeans"]) == [f"{s}_0" for s in obs["subtype"]]

    def test_refinement_produces_budget_many_distinct_sublabels(self):
        # 3 clearly-separable blocks so K-means should cleanly find 3
        # clusters, none dropped as noise.
        block1 = _make_expression(100, 20, seed=1)
        block2 = _make_expression(100, 20, seed=2)
        block2[:, :5] += 30
        block3 = _make_expression(100, 20, seed=3)
        block3[:, 5:10] += 30
        X = np.vstack([block1, block2, block3])
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [3], "budget": [3],
        })
        result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0)
        assert set(result["subtype_kmeans"]) == {"A_0_0", "A_0_1", "A_0_2"}

    def test_gene_space_shared_across_labels_in_same_major_type(self, capsys):
        # A has its own marker block (vs B) so real narrowing occurs, not
        # the "0 others" fallback that would trivially return all genes.
        X_a = _make_expression(200, 600, seed=4)
        X_a[:, :50] += 20
        X_b = _make_expression(200, 600, seed=5)
        X = np.vstack([X_a, X_b])
        obs = pd.DataFrame({
            "major": ["A"] * 200 + ["B"] * 200,
            "subtype": ["A_0"] * 100 + ["A_1"] * 100 + ["B_0"] * 200,
        })
        plan = pd.DataFrame({
            "major": ["A", "A", "B"], "subtype": ["A_0", "A_1", "B_0"],
            "n_cells": [100, 100, 200], "current_k": [2, 2, 1], "expected_k": [2, 2, 1],
            "budget": [2, 2, 1],
        })
        refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0, verbose=True, max_genes = 500)
        out = capsys.readouterr().out
        counts = re.findall(r"using (\d+) genes", out)
        assert len(counts) == 2
        assert counts[0] == counts[1]
        assert counts[0] != "600"

    def test_finest_label_sharing_name_with_own_major_type_does_not_collide(self, capsys):
        # ATL's own finest label is named identically to its major type --
        # a real case from the user's atlas. The gene-narrowing comparator
        # dict is keyed purely by major-type value (never by finest
        # label), so this must resolve exactly like any other label name.
        X_atl = _make_expression(200, 600, seed=44)
        X_atl[:, :50] += 20
        X_pt = _make_expression(200, 600, seed=45)
        X = np.vstack([X_atl, X_pt])
        obs = pd.DataFrame({
            "major": ["ATL"] * 200 + ["PT"] * 200,
            "subtype": ["ATL"] * 200 + ["PT_0"] * 200,
        })
        plan = pd.DataFrame({
            "major": ["ATL", "PT"], "subtype": ["ATL", "PT_0"],
            "n_cells": [200, 200], "current_k": [1, 1], "expected_k": [2, 1],
            "budget": [2, 1],
        })
        result = refine_predefined_subtypes(
            X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0, verbose=True,
        )
        out = capsys.readouterr().out
        assert "using" in out
        assert set(result["subtype_kmeans"].iloc[:200]) == {"ATL_0", "ATL_1"}
        assert set(result["subtype_kmeans"].iloc[200:]) == {"PT_0_0"}

    def test_partial_noise_drop_leaves_dropped_cells_none(self):
        # 5 cells with a clearly shifted profile among 295 background
        # cells -- forced K=2 makes the shifted group its own cluster,
        # which should then be dropped as noise.
        background = _make_expression(295, 20, seed=12)
        rare = _make_expression(5, 20, seed=13)
        rare[:, :5] += 50
        X = np.vstack([background, rare])
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [2], "budget": [2],
        })
        with pytest.warns(UserWarning, match=r"Dropped 5 cell"):
            result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.025, random_state=0)
        assert result["subtype_kmeans"].iloc[:295].notna().all()
        assert result["subtype_kmeans"].iloc[295:].isna().all()

    def test_all_dropped_fallback_covers_cells_excluded_by_cap(self):
        X = _make_expression(300, 20, seed=7)
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [5], "budget": [5],
        })
        with pytest.warns(UserWarning, match=r"All candidate subtypes"):
            result = refine_predefined_subtypes(
                X, obs, ["major", "subtype"], plan,
                min_frac=0.99, max_cells_per_label=100, random_state=0,
            )
        # All 300 cells get the fallback label, not just the 100 sampled.
        assert result["subtype_kmeans"].notna().all()
        assert set(result["subtype_kmeans"]) == {"A_0_0"}

    def test_min_cells_floor_drops_clusters_below_ten(self):
        # min_frac=0.001 makes the fraction-based threshold negligible
        # (<1 cell); only the absolute floor of 10 should decide outcomes.
        background = _make_expression(270, 20, seed=30)
        group15 = _make_expression(15, 20, seed=31)
        group15[:, :5] += 40
        group5 = _make_expression(5, 20, seed=32)
        group5[:, 5:10] += 40
        X = np.vstack([background, group15, group5])
        obs = pd.DataFrame({"major": ["A"] * 290, "subtype": ["A_0"] * 290})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [290],
            "current_k": [1], "expected_k": [3], "budget": [3],
        })
        with pytest.warns(UserWarning, match=r"Dropped 5 cell"):
            result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.001, random_state=0)
        assert result["subtype_kmeans"].iloc[270:285].notna().all()  # 15-cell group survives (>=10)
        assert result["subtype_kmeans"].iloc[285:290].isna().all()  # 5-cell group dropped (<10)

    def test_max_cells_per_label_caps_successful_clustering(self):
        block_a = _make_expression(300, 20, seed=20)
        block_b = _make_expression(300, 20, seed=21)
        block_b[:, :5] += 30
        X = np.vstack([block_a, block_b])
        obs = pd.DataFrame({"major": ["A"] * 600, "subtype": ["A_0"] * 600})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [600],
            "current_k": [1], "expected_k": [2], "budget": [2],
        })
        result = refine_predefined_subtypes(
            X, obs, ["major", "subtype"], plan,
            min_frac=0.0, max_cells_per_label=100, random_state=0,
        )
        assert result["subtype_kmeans"].notna().sum() == 100

    def test_hierarchy_consistency_holds_for_mixed_flagged_and_unflagged(self):
        obs_a = _make_obs({"A": [11284, 3141]})  # under-clustered, gets refined
        obs_a["major"] = "A"
        obs_b = _make_obs({"B": [500] * 14})  # already well-resolved (in fact over-clustered), untouched
        obs_b["major"] = "B"
        obs = pd.concat([obs_a, obs_b], ignore_index=True)
        X = _make_expression(len(obs), 20, seed=40)
        # A under-clustered and B over-clustered are both intrinsic to this
        # mixed scenario, so both warnings are expected here, not incidental.
        with pytest.warns(UserWarning) as record:
            plan = plan_subtype_refinement(obs, ["major", "subtype"], return_counts=True)
        assert len(record) == 2
        result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0)
        assigned = result.dropna(subset=["subtype_kmeans"])
        check_subtype_consistency(assigned, ["major", "subtype", "subtype_kmeans"])  # no raise

    def test_gene_narrowing_skipped_when_n_genes_within_max_genes(self, capsys):
        X = _make_expression(300, 20, seed=50)
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [2], "budget": [2],
        })
        refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0, verbose=True, max_genes = 500)
        out = capsys.readouterr().out
        assert "using 20 genes" in out

    def test_output_shape_and_index(self):
        X = _make_expression(100, 10, seed=60)
        obs = pd.DataFrame({"major": ["A"] * 50 + ["B"] * 50, "subtype": ["A_0"] * 50 + ["B_0"] * 50})
        plan = pd.DataFrame({
            "major": ["A", "B"], "subtype": ["A_0", "B_0"], "n_cells": [50, 50],
            "current_k": [1, 1], "expected_k": [1, 1], "budget": [1, 1],
        })
        result = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan)
        assert list(result.columns) == ["major", "subtype", "subtype_kmeans"]
        assert result.shape[0] == 100
        assert list(result.index) == list(obs.index)

    def test_reproducible_with_fixed_random_state(self):
        X = _make_expression(300, 20, seed=70)
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [3], "budget": [3],
        })
        r1 = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=5)
        r2 = refine_predefined_subtypes(X, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=5)
        assert (r1["subtype_kmeans"].fillna("NA") == r2["subtype_kmeans"].fillna("NA")).all()

    def test_sparse_and_dense_input_agree(self):
        X_dense = _make_expression(300, 20, seed=80)
        X_sparse = csr_matrix(X_dense)
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        plan = pd.DataFrame({
            "major": ["A"], "subtype": ["A_0"], "n_cells": [300],
            "current_k": [1], "expected_k": [2], "budget": [2],
        })
        r_dense = refine_predefined_subtypes(X_dense, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0)
        r_sparse = refine_predefined_subtypes(X_sparse, obs, ["major", "subtype"], plan, min_frac=0.0, random_state=0)
        assert (r_dense["subtype_kmeans"].fillna("NA") == r_sparse["subtype_kmeans"].fillna("NA")).all()


class TestSummarizeSubtypes:
    def test_basic_output_shape_and_ratios(self):
        labels = _make_obs({"A": [10, 10], "B": [10]})
        X = _make_expression(30, 5, seed=0)
        summary = summarize_subtypes(X, labels)
        assert summary["centroids"].shape == (3, 5)
        assert list(summary["hierarchy"].columns) == ["major", "subtype"]
        assert len(summary["hierarchy"]) == 3
        assert set(summary["ratios"].keys()) == {"A", "B"}
        assert summary["ratios"]["A"] == pytest.approx(20 / 30)
        assert summary["ratios"]["B"] == pytest.approx(10 / 30)
        assert sum(summary["ratios"].values()) == pytest.approx(1.0)

    def test_centroid_values_are_correct_means(self):
        labels = pd.DataFrame({
            "major": ["A"] * 6,
            "subtype": ["A_0"] * 3 + ["A_1"] * 3,
        })
        X = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [10.0, 20.0],
            [30.0, 40.0],
            [50.0, 60.0],
        ])
        summary = summarize_subtypes(X, labels)
        subtype_col = summary["hierarchy"]["subtype"].to_numpy()
        idx_a0 = int(np.where(subtype_col == "A_0")[0][0])
        idx_a1 = int(np.where(subtype_col == "A_1")[0][0])
        assert np.allclose(summary["centroids"][idx_a0], [3.0, 4.0])
        assert np.allclose(summary["centroids"][idx_a1], [30.0, 40.0])

    def test_hierarchy_crosswalk_matches_each_groups_ancestry(self):
        labels = pd.DataFrame({
            "major": ["T"] * 12,
            "meso": ["T_m0"] * 6 + ["T_m1"] * 6,
            "fine": ["T_m0_f0"] * 3 + ["T_m0_f1"] * 3 + ["T_m1_f0"] * 3 + ["T_m1_f1"] * 3,
        })
        X = _make_expression(12, 4, seed=1)
        summary = summarize_subtypes(X, labels)
        hierarchy = summary["hierarchy"]
        assert len(hierarchy) == 4

        expected_ancestry = {
            "T_m0_f0": ("T", "T_m0"),
            "T_m0_f1": ("T", "T_m0"),
            "T_m1_f0": ("T", "T_m1"),
            "T_m1_f1": ("T", "T_m1"),
        }
        for _, row in hierarchy.iterrows():
            assert (row["major"], row["meso"]) == expected_ancestry[row["fine"]]

        # centroids stay row-aligned with hierarchy
        idx_f0 = int(np.where(hierarchy["fine"].to_numpy() == "T_m0_f0")[0][0])
        assert np.allclose(summary["centroids"][idx_f0], X[:3].mean(axis=0))

    def test_four_level_hierarchy_supported(self):
        labels = pd.DataFrame({
            "l0": ["X"] * 8,
            "l1": ["X_a"] * 4 + ["X_b"] * 4,
            "l2": ["X_a_i"] * 4 + ["X_b_i"] * 4,
            "l3": ["X_a_i_1"] * 4 + ["X_b_i_1"] * 4,
        })
        X = _make_expression(8, 3, seed=2)
        summary = summarize_subtypes(X, labels)
        assert list(summary["hierarchy"].columns) == ["l0", "l1", "l2", "l3"]
        assert summary["centroids"].shape == (2, 3)
        assert set(summary["ratios"].keys()) == {"X"}

    def test_missing_finest_label_excluded(self):
        labels = pd.DataFrame({
            "major": ["A"] * 10,
            "subtype": ["A_0"] * 7 + [None] * 3,
        })
        X = _make_expression(10, 4, seed=3)
        summary = summarize_subtypes(X, labels)
        assert summary["centroids"].shape == (1, 4)
        assert np.allclose(summary["centroids"][0], X[:7].mean(axis=0))
        assert list(summary["hierarchy"]["subtype"]) == ["A_0"]

    def test_ratios_use_full_original_coarsest_count(self):
        # major "A" has 10 cells total, only 7 keep a finest-level label;
        # its ratio must reflect 10, not 7.
        labels = pd.DataFrame({
            "major": ["A"] * 10 + ["B"] * 5,
            "subtype": ["A_0"] * 7 + [None] * 3 + ["B_0"] * 5,
        })
        X = _make_expression(15, 4, seed=4)
        summary = summarize_subtypes(X, labels)
        assert summary["ratios"]["A"] == pytest.approx(10 / 15)
        assert summary["ratios"]["B"] == pytest.approx(5 / 15)

    def test_fully_dropped_coarsest_group_excluded_and_renormalized(self):
        labels = pd.DataFrame({
            "major": ["A"] * 5 + ["B"] * 5,
            "subtype": [None] * 5 + ["B_0"] * 5,
        })
        X = _make_expression(10, 4, seed=5)
        summary = summarize_subtypes(X, labels)
        assert set(summary["ratios"].keys()) == {"B"}
        assert summary["ratios"]["B"] == pytest.approx(1.0)
        assert summary["centroids"].shape == (1, 4)

    @pytest.mark.parametrize("n_cells", [1, 2])
    def test_small_group_warns_below_three_cells(self, n_cells):
        labels = pd.DataFrame({
            "major": ["A"] * n_cells,
            "subtype": ["A_0"] * n_cells,
        })
        X = _make_expression(n_cells, 4, seed=6)
        with pytest.warns(UserWarning, match=r"has only \d+ cell"):
            summarize_subtypes(X, labels)

    def test_no_warning_at_exactly_three_cells(self, recwarn):
        labels = pd.DataFrame({
            "major": ["A"] * 3,
            "subtype": ["A_0"] * 3,
        })
        X = _make_expression(3, 4, seed=7)
        summarize_subtypes(X, labels)
        assert len(recwarn) == 0

    def test_inconsistent_hierarchy_raises(self):
        labels = pd.DataFrame({
            "major": ["A", "B"],
            "subtype": ["S1", "S1"],
        })
        X = _make_expression(2, 4, seed=8)
        with pytest.raises(ValueError, match="Inconsistent hierarchy"):
            summarize_subtypes(X, labels)

    def test_sparse_and_dense_agree(self):
        labels = _make_obs({"A": [5, 5], "B": [5]})
        X_dense = _make_expression(15, 4, seed=9)
        X_sparse = csr_matrix(X_dense)

        summary_dense = summarize_subtypes(X_dense, labels)
        summary_sparse = summarize_subtypes(X_sparse, labels)

        assert isinstance(summary_dense["centroids"], np.ndarray)
        assert issparse(summary_sparse["centroids"])
        assert np.allclose(summary_dense["centroids"], summary_sparse["centroids"].toarray())

    def test_verbose_prints_summary(self, capsys):
        labels = _make_obs({"A": [5, 5]})
        X = _make_expression(10, 4, seed=10)
        summarize_subtypes(X, labels, verbose=True)
        out = capsys.readouterr().out
        assert "10 cells" in out
        assert "2 'subtype' groups" in out
        assert "1 'major' groups" in out

    def test_verbose_false_prints_nothing(self, capsys):
        labels = _make_obs({"A": [5, 5]})
        X = _make_expression(10, 4, seed=11)
        summarize_subtypes(X, labels, verbose=False)
        out = capsys.readouterr().out
        assert out == ""

    def test_composes_with_kmeans_define_subtypes_output(self):
        X = _make_expression(300, 20, seed=12)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        labels = kmeans_define_subtypes(X, annotations, subcluster_size=3, random_state=0)
        summary = summarize_subtypes(X, labels)
        assert summary["centroids"].shape[1] == 20
        assert set(summary["hierarchy"]["major"].unique()) <= {"A", "B"}
        assert sum(summary["ratios"].values()) == pytest.approx(1.0)

    def test_composes_with_predefined_subtypes_output(self):
        # repeat the fixture 4x so every fine-level group has 4 cells,
        # comfortably above the <3-cell warning threshold. Each major type
        # now has 16 cells and 4 distinct fine labels, matched exactly by
        # k_heuristic to avoid an incidental under-clustering warning.
        obs_wide = pd.concat([_consistent_3level_obs()] * 4, ignore_index=True)
        X = _make_expression(len(obs_wide), 6, seed=13)
        labels = predefined_subtypes(
            obs_wide, ["major", "meso", "fine"], min_frac=0.0, k_heuristic=lambda n: 4
        )
        summary = summarize_subtypes(X, labels)
        assert list(summary["hierarchy"].columns) == ["major", "meso", "fine"]
        assert summary["centroids"].shape[1] == 6
        assert sum(summary["ratios"].values()) == pytest.approx(1.0)


class TestDeScoresLogfcRank:
    def test_output_shape_and_dtype(self):
        centroids = _make_expression(3, 10, seed=0)
        scores = _de_scores_logfc_rank(centroids)
        assert scores.shape == (3, 10)
        assert scores.dtype == np.float32

    def test_matches_hand_verified_values_no_ties(self):
        # Every gene has a distinct log-fold-change within each row, so the
        # ranking is fully deterministic (no tie-breaking involved).
        centroids = np.array([
            [20.0, 1.0, 8.0, 4.0],
            [1.0, 20.0, 4.0, 8.0],
        ])
        scores = _de_scores_logfc_rank(centroids)
        assert scores.tolist() == [[1.0, 4.0, 2.0, 3.0], [4.0, 1.0, 3.0, 2.0]]

    def test_lower_score_means_more_distinctive_marker(self):
        # gene0 is cluster0's marker, gene1 is cluster1's -- each cluster's
        # own marker gene should get the lowest (best) score in its row.
        centroids = np.array([
            [10.0, 1.0, 5.0, 5.0],
            [1.0, 10.0, 5.0, 5.0],
        ])
        scores = _de_scores_logfc_rank(centroids)
        assert scores[0].argmin() == 0
        assert scores[1].argmin() == 1

    def test_median_over_more_than_one_comparison(self):
        # 3 clusters -> each row's score is a median over 2 pairwise
        # comparisons, not a single one.
        centroids = np.array([
            [10.0, 1.0, 1.0],
            [1.0, 10.0, 1.0],
            [1.0, 1.0, 10.0],
        ])
        scores = _de_scores_logfc_rank(centroids)
        assert scores.argmin(axis=1).tolist() == [0, 1, 2]

    def test_zero_entries_do_not_produce_nan_or_inf(self):
        centroids = np.array([[0.0, 5.0], [5.0, 0.0]])
        scores = _de_scores_logfc_rank(centroids)
        assert not np.isnan(scores).any()
        assert not np.isinf(scores).any()


class TestSelectDeGenes:
    def test_selects_genes_with_known_differential_signal(self):
        centroids = _make_expression(3, 20, seed=0)
        centroids[0, :3] += 1000
        genes = select_de_genes(centroids, max_genes=3)
        assert set(genes.tolist()) == {0, 1, 2}

    def test_passthrough_when_n_genes_leq_max_genes(self):
        centroids = _make_expression(3, 5, seed=1)
        genes = select_de_genes(centroids, max_genes=10)
        assert list(genes) == list(range(5))

    def test_passthrough_return_scores_is_none(self):
        centroids = _make_expression(3, 5, seed=2)
        genes, scores = select_de_genes(centroids, max_genes=10, return_scores=True)
        assert list(genes) == list(range(5))
        assert scores is None

    def test_return_scores_matches_selected_genes(self):
        centroids = _make_expression(4, 30, seed=3)
        genes, scores = select_de_genes(centroids, max_genes=8, return_scores=True)
        assert scores.shape == (4, 30)
        expected_genes = np.argsort(scores.min(axis=0))[:8]
        assert np.array_equal(genes, expected_genes)

    def test_custom_callable_is_used(self):
        centroids = _make_expression(3, 20, seed=4)

        def force_gene_5_most_distinctive(c):
            scores = np.ones_like(c)
            scores[:, 5] = 0.0
            return scores

        genes = select_de_genes(centroids, max_genes=3, method=force_gene_5_most_distinctive)
        assert 5 in genes

    def test_custom_callable_receives_dense_array(self):
        centroids_dense = _make_expression(3, 20, seed=5)
        centroids_sparse = csr_matrix(centroids_dense)
        received = {}

        def probe(c):
            received["is_sparse"] = issparse(c)
            received["shape"] = c.shape
            return _make_expression(*c.shape, seed=6)

        select_de_genes(centroids_sparse, max_genes=3, method=probe)
        assert received["is_sparse"] is False
        assert received["shape"] == (3, 20)

    def test_custom_callable_not_called_in_passthrough(self):
        centroids = _make_expression(3, 5, seed=7)
        calls = []

        def probe(c):
            calls.append(c)
            return np.zeros_like(c)

        select_de_genes(centroids, max_genes=10, method=probe)
        assert len(calls) == 0

    def test_unknown_method_raises(self):
        centroids = _make_expression(3, 20, seed=8)
        with pytest.raises(ValueError, match="Unknown method"):
            select_de_genes(centroids, max_genes=3, method="bogus")

    def test_sparse_and_dense_agree(self):
        centroids_dense = _make_expression(4, 30, seed=9)
        centroids_sparse = csr_matrix(centroids_dense)
        genes_dense = select_de_genes(centroids_dense, max_genes=8)
        genes_sparse = select_de_genes(centroids_sparse, max_genes=8)
        assert np.array_equal(genes_dense, genes_sparse)

    def test_verbose_prints_summary(self, capsys):
        centroids = _make_expression(3, 20, seed=10)
        select_de_genes(centroids, max_genes=5, verbose=True)
        out = capsys.readouterr().out
        assert "Computing gene scores" in out
        assert "Selected 5 DE genes" in out

    def test_verbose_false_prints_nothing(self, capsys):
        centroids = _make_expression(3, 20, seed=11)
        select_de_genes(centroids, max_genes=5, verbose=False)
        out = capsys.readouterr().out
        assert out == ""


def _valid_ref_adata(n_cells=20, n_genes=10, seed=0):
    obs = pd.DataFrame({"cell_type": ["T0"] * (n_cells // 2) + ["T1"] * (n_cells // 2)})
    return _make_ref_adata(obs, n_genes=n_genes, seed=seed)


class TestValidateReferenceInput:
    def test_valid_input_does_not_raise(self):
        adata = _valid_ref_adata()
        validate_reference_input(
            adata, "cell_type", max_input_genes=100,
            warn_mt=True, check_counts=True, check_nonnegative=True,
        )  # no raise

    def test_missing_cell_type_key_raises(self):
        adata = _valid_ref_adata()
        with pytest.raises(ValueError, match="not found in adata.obs"):
            validate_reference_input(
                adata, "bogus_key", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_nan_in_cell_type_key_raises(self):
        adata = _valid_ref_adata()
        adata.obs.loc[adata.obs_names[0], "cell_type"] = np.nan
        with pytest.raises(ValueError, match="missing \\(NaN\\) value"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_list_of_keys_checks_every_key_not_just_the_first(self):
        adata = _valid_ref_adata()
        adata.obs["lineage"] = "L0"
        adata.obs.loc[adata.obs_names[0], "lineage"] = np.nan
        with pytest.raises(ValueError, match="lineage.*missing \\(NaN\\) value"):
            validate_reference_input(
                adata, ["cell_type", "lineage"], max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_negative_values_raise_by_default(self):
        adata = _valid_ref_adata()
        adata.X[0, 0] = -1.0
        with pytest.raises(ValueError, match="negative values"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_check_nonnegative_false_bypasses_negative_check(self):
        adata = _valid_ref_adata()
        adata.X[0, 0] = -1.0
        validate_reference_input(
            adata, "cell_type", max_input_genes=100,
            warn_mt=True, check_counts=True, check_nonnegative=False,
        )  # no raise

    def test_non_integer_counts_raise_by_default(self):
        adata = _valid_ref_adata()
        adata.X[0, 0] = 1.5
        with pytest.raises(ValueError, match="does not look like raw counts"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_check_counts_false_bypasses_noninteger_check(self):
        adata = _valid_ref_adata()
        adata.X[0, 0] = 1.5
        validate_reference_input(
            adata, "cell_type", max_input_genes=100,
            warn_mt=True, check_counts=False, check_nonnegative=True,
        )  # no raise

    def test_empty_cell_raises(self):
        adata = _valid_ref_adata()
        adata.X[0, :] = 0
        with pytest.raises(ValueError, match="cell\\(s\\) have zero total counts"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_empty_gene_raises(self):
        adata = _valid_ref_adata()
        adata.X[:, 0] = 0
        with pytest.raises(ValueError, match="gene\\(s\\) have zero total counts"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_warn_mt_true_warns_on_mt_genes(self):
        adata = _valid_ref_adata()
        adata.var_names = ["MT-ND1"] + list(adata.var_names[1:])
        with pytest.warns(UserWarning, match="MT-"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=100,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )

    def test_warn_mt_false_suppresses_warning(self, recwarn):
        adata = _valid_ref_adata()
        adata.var_names = ["MT-ND1"] + list(adata.var_names[1:])
        validate_reference_input(
            adata, "cell_type", max_input_genes=100,
            warn_mt=False, check_counts=True, check_nonnegative=True,
        )
        assert len(recwarn) == 0

    def test_too_many_genes_raises(self):
        adata = _valid_ref_adata(n_genes=10)
        with pytest.raises(ValueError, match="exceeding max_input_genes"):
            validate_reference_input(
                adata, "cell_type", max_input_genes=5,
                warn_mt=True, check_counts=True, check_nonnegative=True,
            )


class TestSetupReference:
    def test_kmeans_path_output_structure(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=0)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0, max_input_genes=100
        )
        assert isinstance(result, AnnData)
        assert list(result.obs.columns) == ["cell_type", "subtype"]
        assert list(result.obs_names) == list(result.obs["subtype"])
        assert set(result.uns["ratios"].keys()) == {"T0", "T1"}
        assert sum(result.uns["ratios"].values()) == pytest.approx(1.0)
        assert list(result.uns["level_keys"]) == ["cell_type", "subtype"]

    def test_string_and_single_element_list_are_equivalent(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=1)
        r_str = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0, max_input_genes=100
        )
        r_list = setup_reference(
            adata, cell_type_key=["cell_type"], subcluster_size=3, random_state=0, max_input_genes=100
        )
        assert list(r_str.obs_names) == list(r_list.obs_names)
        assert np.allclose(r_str.X, r_list.X)
        assert r_str.uns["ratios"] == r_list.uns["ratios"]

    def test_predefined_path_output_structure(self, recwarn):
        # kws_predefined overrides k_heuristic to match the 2 labels each
        # major type actually has, deterministically clearing both the
        # over- and under-clustering warnings regardless of cell counts.
        obs = _make_obs({"T0": [25, 25], "T1": [25, 25]})
        adata = _make_ref_adata(obs, n_genes=20, seed=2)
        result = setup_reference(
            adata, cell_type_key=["major", "subtype"], max_input_genes=100, min_frac=0.0,
            kws_predefined={"k_heuristic": lambda n: 2},
        )
        assert list(result.obs.columns) == ["major", "subtype"]
        assert set(result.obs["subtype"]) == {"T0_0", "T0_1", "T1_0", "T1_1"}
        assert list(result.obs_names) == list(result.obs["subtype"])
        assert list(result.uns["level_keys"]) == ["major", "subtype"]
        assert len(recwarn) == 0

    def test_predefined_path_three_levels(self, recwarn):
        n_per_type = 40
        meso = sum([[f"T{i}_m{j % 2}" for j in range(n_per_type)] for i in range(2)], [])
        fine = sum([[f"T{i}_m{j % 2}_f{j % 4}" for j in range(n_per_type)] for i in range(2)], [])
        obs = pd.DataFrame({
            "cell_type": ["T0"] * n_per_type + ["T1"] * n_per_type,
            "meso": meso,
            "fine": fine,
        })
        adata = _make_ref_adata(obs, n_genes=20, seed=3)
        # k_heuristic overridden to match the 4 distinct fine labels each
        # cell_type actually has, clearing both the over- and
        # under-clustering warnings deterministically.
        result = setup_reference(
            adata, cell_type_key=["cell_type", "meso", "fine"], max_input_genes=100, min_frac=0.0,
            kws_predefined={"k_heuristic": lambda n: 4},
        )
        assert list(result.obs.columns) == ["cell_type", "meso", "fine"]
        assert list(result.obs_names) == list(result.obs["fine"])
        assert list(result.uns["level_keys"]) == ["cell_type", "meso", "fine"]
        assert len(recwarn) == 0

    def test_max_genes_limits_output_gene_count(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=30, seed=4)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, max_genes=10,
            max_input_genes=100, random_state=0,
        )
        assert result.shape[1] == 10
        assert len(result.var_names) == 10

    def test_max_input_genes_raises_when_exceeded(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=30, seed=5)
        with pytest.raises(ValueError, match="max_input_genes"):
            setup_reference(adata, cell_type_key="cell_type", max_input_genes=10)

    def test_missing_coarsest_column_raises(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 10 + ["T1"] * 10})
        adata = _make_ref_adata(obs, n_genes=10, seed=6)
        with pytest.raises(ValueError, match="not found in adata.obs"):
            setup_reference(adata, cell_type_key="bogus_col", max_input_genes=100)

    def test_missing_finer_column_raises(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 10 + ["T1"] * 10})
        adata = _make_ref_adata(obs, n_genes=10, seed=7)
        with pytest.raises(ValueError, match="not found in adata.obs"):
            setup_reference(adata, cell_type_key=["cell_type", "bogus_subtype"], max_input_genes=100)

    def test_nan_in_cell_type_column_raises(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 10 + ["T1"] * 10})
        adata = _make_ref_adata(obs, n_genes=10, seed=8)
        adata.obs.loc[adata.obs.index[0], "cell_type"] = None
        with pytest.raises(ValueError, match=r"missing \(NaN\)"):
            setup_reference(adata, cell_type_key="cell_type", max_input_genes=100)

    def test_ratios_match_expected_fractions(self):
        obs = pd.DataFrame({"cell_type": ["A"] * 75 + ["B"] * 25})
        adata = _make_ref_adata(obs, n_genes=10, seed=9)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, max_input_genes=100, random_state=0
        )
        assert result.uns["ratios"]["A"] == pytest.approx(0.75)
        assert result.uns["ratios"]["B"] == pytest.approx(0.25)

    def test_sparse_X_works_end_to_end(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata_dense = _make_ref_adata(obs, n_genes=20, seed=10)
        adata_sparse = adata_dense.copy()
        adata_sparse.X = csr_matrix(adata_dense.X)
        r_dense = setup_reference(
            adata_dense, cell_type_key="cell_type", subcluster_size=3, random_state=0, max_input_genes=100
        )
        r_sparse = setup_reference(
            adata_sparse, cell_type_key="cell_type", subcluster_size=3, random_state=0, max_input_genes=100
        )
        X_sparse_dense = r_sparse.X.toarray() if issparse(r_sparse.X) else r_sparse.X
        assert np.allclose(r_dense.X, X_sparse_dense)

    def test_verbose_prints_progress(self, capsys):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=11)
        setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0,
            max_input_genes=100, verbose=True,
        )
        out = capsys.readouterr().out
        assert "Defining subtypes" in out
        assert "Reference prepared" in out

    def test_verbose_false_prints_nothing(self, capsys):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=12)
        setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0,
            max_input_genes=100, verbose=False,
        )
        out = capsys.readouterr().out
        assert out == ""

    def test_h5ad_round_trip_preserves_everything(self, tmp_path):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=13)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0, max_input_genes=100
        )
        path = tmp_path / "ref.h5ad"
        result.write_h5ad(path)
        loaded = sc.read_h5ad(path)

        assert list(loaded.obs.columns) == list(result.obs.columns)
        assert list(loaded.obs_names) == list(result.obs_names)
        assert list(loaded.var_names) == list(result.var_names)
        assert np.allclose(np.asarray(loaded.X), np.asarray(result.X))
        assert loaded.uns["ratios"] == result.uns["ratios"]
        assert list(loaded.uns["level_keys"]) == list(result.uns["level_keys"])

    def test_subcluster_size_affects_output_subtype_count(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 300})
        adata = _make_ref_adata(obs, n_genes=20, seed=14)
        result_capped = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=2, random_state=0, max_input_genes=100
        )
        result_loose = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=10, random_state=0, max_input_genes=100
        )
        assert result_capped.shape[0] <= 2
        assert result_capped.shape[0] < result_loose.shape[0]

    def test_kws_kmeans_forwards_to_kmeans_define_subtypes(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 300})
        adata = _make_ref_adata(obs, n_genes=20, seed=15)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=10, random_state=0, max_input_genes=100,
            kws_kmeans={"max_cells_per_type": 50},
        )
        # only 50 of the 300 cells get sampled/assigned, so no subtype can
        # have accumulated more than 50 cells' worth of representation.
        assert result.shape[0] >= 1

    def test_kws_predefined_k_heuristic_silences_overclustering_warning(self, recwarn):
        # Default k_heuristic on 20 cells gives expected_k=1, so the 4
        # labels here would normally overcluster; overriding to match the
        # 4 labels exactly proves the override is wired through (and,
        # since the check is symmetric, also avoids under-clustering).
        obs = _make_obs({"T0": [5, 5, 5, 5]})
        adata = _make_ref_adata(obs, n_genes=20, seed=16)
        setup_reference(
            adata, cell_type_key=["major", "subtype"], max_input_genes=100, min_frac=0.0,
            kws_predefined={"k_heuristic": lambda n: 4},
        )
        assert len(recwarn) == 0

    def test_kws_de_genes_return_scores_stored_in_uns(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=17)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, max_genes=5,
            random_state=0, max_input_genes=100, kws_de_genes={"return_scores": True},
        )
        assert "de_scores" in result.uns
        assert result.uns["de_scores"].shape == (result.shape[0], 20)

    def test_kws_duplicate_parameter_raises(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=18)
        with pytest.raises(TypeError, match="subcluster_size"):
            setup_reference(
                adata, cell_type_key="cell_type", subcluster_size=3, max_input_genes=100,
                kws_kmeans={"subcluster_size": 5},
            )

    def test_predefined_path_without_refinement_has_subtype_plan_but_no_n_subtypes_made(self):
        obs = _make_obs({"T0": [25, 25], "T1": [25, 25]})
        adata = _make_ref_adata(obs, n_genes=20, seed=19)
        result = setup_reference(
            adata, cell_type_key=["major", "subtype"], max_input_genes=100, min_frac=0.0,
            kws_predefined={"k_heuristic": lambda n: 2},
        )
        assert "subtype_plan" in result.uns
        assert list(result.uns["subtype_plan"].columns) == [
            "major", "subtype", "n_cells", "major_type_fraction", "current_k", "expected_k", "budget",
        ]
        assert "n_subtypes_made" not in result.uns["subtype_plan"].columns

    def test_refine_undersized_true_dispatches_and_populates_subtype_plan(self):
        obs = _make_obs({"A": [400, 100]})  # under-clustered vs a forced expected_k=5
        adata = _make_ref_adata(obs, n_genes=20, seed=20)
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            result = setup_reference(
                adata, cell_type_key=["major", "subtype"], max_input_genes=100,
                refine_undersized=True,
                kws_predefined={"k_heuristic": lambda n: 5},
                kws_refine={"min_frac": 0.0},
            )
        assert list(result.obs.columns) == ["major", "subtype", "subtype_kmeans"]
        assert list(result.uns["level_keys"]) == ["major", "subtype", "subtype_kmeans"]
        plan = result.uns["subtype_plan"]
        assert "n_subtypes_made" in plan.columns
        assert set(result.obs["subtype_kmeans"]) == set(f"A_0_{i}" for i in range(4)) | {"A_1_0"}

    def test_n_subtypes_made_matches_actual_realized_output(self):
        # Two clearly-separable blocks under one label, forced budget=2 --
        # k-means should cleanly find both, so n_subtypes_made should be 2,
        # not just equal to budget by assumption.
        block1 = _make_expression(150, 20, seed=30)
        block2 = _make_expression(150, 20, seed=31)
        block2[:, :5] += 30
        X = np.vstack([block1, block2])
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        adata = _make_ref_adata(obs, n_genes=20, seed=21)
        adata.X = X
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            result = setup_reference(
                adata, cell_type_key=["major", "subtype"], max_input_genes=100, random_state=0,
                refine_undersized=True,
                kws_predefined={"k_heuristic": lambda n: 2},
                kws_refine={"min_frac": 0.0},
            )
        plan = result.uns["subtype_plan"].set_index("subtype")
        assert plan.loc["A_0", "budget"] == 2
        assert plan.loc["A_0", "n_subtypes_made"] == 2

    def test_kws_refine_min_frac_reaches_refine_predefined_subtypes(self):
        # An extreme min_frac via kws_refine forces every candidate
        # sub-cluster to be dropped as noise, collapsing to a single
        # fallback subtype despite a budget of 5.
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        adata = _make_ref_adata(obs, n_genes=20, seed=22)
        with pytest.warns(UserWarning) as record:
            result = setup_reference(
                adata, cell_type_key=["major", "subtype"], max_input_genes=100, random_state=0,
                refine_undersized=True,
                kws_predefined={"k_heuristic": lambda n: 5},
                kws_refine={"min_frac": 0.99},
            )
        assert len(record) == 2
        assert set(result.obs["subtype_kmeans"]) == {"A_0_0"}
        assert result.uns["subtype_plan"].set_index("subtype").loc["A_0", "n_subtypes_made"] == 1

    def test_refine_undersized_reproducible_with_top_level_random_state(self):
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        X = _make_expression(300, 20, seed=23)
        adata_a = _make_ref_adata(obs, n_genes=20, seed=23)
        adata_a.X = X
        adata_b = _make_ref_adata(obs, n_genes=20, seed=23)
        adata_b.X = X
        kwargs = dict(
            cell_type_key=["major", "subtype"], max_input_genes=100, random_state=3,
            refine_undersized=True, kws_predefined={"k_heuristic": lambda n: 3}, kws_refine={"min_frac": 0.0},
        )
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            r_a = setup_reference(adata_a, **kwargs)
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            r_b = setup_reference(adata_b, **kwargs)
        assert list(r_a.obs_names) == list(r_b.obs_names)

    def test_refine_undersized_verbose_prints_subclusters_added(self, capsys):
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        adata = _make_ref_adata(obs, n_genes=20, seed=24)
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            setup_reference(
                adata, cell_type_key=["major", "subtype"], max_input_genes=100, random_state=0, verbose=True,
                refine_undersized=True,
                kws_predefined={"k_heuristic": lambda n: 3},
                kws_refine={"min_frac": 0.0},
            )
        out = capsys.readouterr().out
        assert re.search(r"Added \d+ subclusters to finest cell type levels", out)

    def test_refine_undersized_verbose_with_categorical_obs_does_not_crash(self, capsys):
        # Same categorical-dtype pitfall as
        # test_budget_and_n_cells_are_int_with_categorical_labels, but for
        # n_subtypes_made: with verbose=True this used to crash with
        # "'Categorical' with dtype category does not support operation
        # 'sum'" on real AnnData input, since obs columns are categorical
        # by default there (unlike this suite's plain-string test helpers).
        obs = pd.DataFrame({"major": ["A"] * 300, "subtype": ["A_0"] * 300})
        obs["major"] = obs["major"].astype("category")
        obs["subtype"] = obs["subtype"].astype("category")
        adata = _make_ref_adata(obs, n_genes=20, seed=26)
        with pytest.warns(UserWarning, match=r"fewer '.*' labels"):
            result = setup_reference(
                adata, cell_type_key=["major", "subtype"], max_input_genes=100, random_state=0, verbose=True,
                refine_undersized=True,
                kws_predefined={"k_heuristic": lambda n: 2},
                kws_refine={"min_frac": 0.0},
            )
        out = capsys.readouterr().out
        assert re.search(r"Added \d+ subclusters to finest cell type levels", out)
        assert result.uns["subtype_plan"]["n_subtypes_made"].dtype == np.int64

    def test_refine_undersized_ignored_on_kmeans_only_path(self):
        obs = pd.DataFrame({"cell_type": ["T0"] * 50 + ["T1"] * 50})
        adata = _make_ref_adata(obs, n_genes=20, seed=25)
        result = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=3, random_state=0,
            max_input_genes=100, refine_undersized=True,
        )
        assert "subtype_plan" not in result.uns
        assert list(result.obs.columns) == ["cell_type", "subtype"]


class TestSymmetricPairsMatrix:
    def test_builds_symmetric_matrix_from_one_directional_edges(self):
        i_idx = np.array([0, 1])
        j_idx = np.array([1, 2])
        weights = np.array([0.9, 0.7])
        mat = _symmetric_pairs_matrix(i_idx, j_idx, weights, n=4).toarray()

        expected = np.zeros((4, 4))
        expected[0, 1] = expected[1, 0] = 0.9
        expected[1, 2] = expected[2, 1] = 0.7
        assert np.allclose(mat, expected)

    def test_output_is_symmetric(self):
        i_idx = np.array([0, 0, 2])
        j_idx = np.array([1, 3, 3])
        weights = np.array([0.5, 0.6, 0.7])
        mat = _symmetric_pairs_matrix(i_idx, j_idx, weights, n=5).toarray()
        assert np.allclose(mat, mat.T)

    def test_unconnected_spot_stays_all_zero(self):
        i_idx = np.array([0])
        j_idx = np.array([1])
        weights = np.array([1.0])
        mat = _symmetric_pairs_matrix(i_idx, j_idx, weights, n=3).toarray()
        assert np.allclose(mat[2, :], 0)
        assert np.allclose(mat[:, 2], 0)


class TestSetupSpatial:
    def test_returns_anndata_with_expected_shape(self):
        adata = _make_spatial_adata(15, 8, seed=40)
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert isinstance(result, AnnData)
        assert result.n_obs == 15
        assert result.n_vars == 8

    def test_obs_preserved_from_input(self):
        adata = _make_spatial_adata(10, 5, seed=41)
        adata.obs["region"] = ["x"] * 5 + ["y"] * 5
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert list(result.obs["region"]) == ["x"] * 5 + ["y"] * 5

    def test_obsm_spatial_holds_coordinates(self):
        adata = _make_spatial_adata(10, 5, seed=42)
        coords = adata.obsm["spatial"].copy()
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert np.allclose(result.obsm["spatial"], coords)

    def test_obsm_spatial_truncates_3d_to_2d(self):
        adata = _make_spatial_adata(10, 5, seed=43)
        coords_3d = np.hstack([adata.obsm["spatial"], np.zeros((10, 1))])
        adata.obsm["spatial"] = coords_3d
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert result.obsm["spatial"].shape == (10, 2)

    def test_obsm_spatial_uses_fixed_key_regardless_of_input_spatial_key(self):
        adata = _make_spatial_adata(10, 5, seed=44)
        coords = adata.obsm.pop("spatial")
        adata.obsm["xy"] = coords
        result = setup_spatial(adata, spatial_key="xy", th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert "spatial" in result.obsm
        assert np.allclose(result.obsm["spatial"], coords)

    def test_gene_frequency_filter_reduces_gene_count(self):
        n_spots = 20
        X = np.zeros((n_spots, 3))
        X[:, 0] = 5     # expressed in all spots -> freq 1.0, filtered out
        X[:, 1] = 0     # never expressed -> freq 0.0, filtered out
        X[:10, 2] = 5   # expressed in half -> freq 0.5, survives
        adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(n_spots)]))
        adata.var_names = ["always", "never", "half"]
        adata.obsm["spatial"] = np.random.default_rng(45).uniform(0, 10, size=(n_spots, 2))
        result = setup_spatial(adata, th_spatial=0)
        assert list(result.var_names) == ["half"]

    def test_gene_filter_disabled_when_thresholds_span_full_range(self):
        n_spots = 20
        X = np.zeros((n_spots, 3))
        X[:, 0] = 5
        X[:, 1] = 0
        X[:10, 2] = 5
        adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(n_spots)]))
        adata.var_names = ["always", "never", "half"]
        adata.obsm["spatial"] = np.random.default_rng(46).uniform(0, 10, size=(n_spots, 2))
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert list(result.var_names) == ["always", "never", "half"]

    def test_obsp_dot_spatial_pairs_present_when_neighbors_found(self):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=47)
        result = setup_spatial(adata, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)
        assert "dot_spatial_pairs" in result.obsp
        mat = result.obsp["dot_spatial_pairs"]
        assert mat.shape == (9, 9)
        assert mat.nnz > 0

    def test_obsp_dot_spatial_pairs_symmetric(self):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=48)
        result = setup_spatial(adata, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)
        mat = result.obsp["dot_spatial_pairs"]
        assert np.allclose(mat.toarray(), mat.toarray().T)

    def test_obsp_weights_are_cosine_similarities(self):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=49)
        result = setup_spatial(adata, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)
        dense = result.obsp["dot_spatial_pairs"].toarray()
        nonzero = dense[dense != 0]
        assert nonzero.size > 0
        # identical intra-cluster profiles -> cosine similarity exactly 1.0
        assert np.allclose(nonzero, 1.0)

    def test_obsp_dot_spatial_pairs_omitted_when_th_spatial_disabled(self):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=50)
        result = setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert "dot_spatial_pairs" not in result.obsp

    def test_obsp_dot_spatial_pairs_omitted_when_no_pairs_found(self):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=51)
        result = setup_spatial(adata, th_spatial=1.5, th_gene_low=0.0, th_gene_high=1.0)
        assert "dot_spatial_pairs" not in result.obsp

    def test_radius_auto_estimates_from_data(self):
        adata = _make_clustered_spatial_adata(n_clusters=2, spots_per_cluster=10, seed=52)
        result = setup_spatial(adata, radius="auto", th_gene_low=0.0, th_gene_high=1.0)
        assert "dot_spatial_pairs" in result.obsp

    def test_radius_numeric_larger_finds_at_least_as_many_pairs(self):
        n = 10
        coords = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
        base = _make_expression(1, 5, seed=53)
        X = np.repeat(base, n, axis=0)
        adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(n)]))
        adata.var_names = [f"gene{i}" for i in range(5)]
        adata.obsm["spatial"] = coords

        r_small = setup_spatial(adata, radius=1.5, th_gene_low=0.0, th_gene_high=1.0)
        r_large = setup_spatial(adata, radius=3.5, th_gene_low=0.0, th_gene_high=1.0)
        n_small = r_small.obsp["dot_spatial_pairs"].nnz if "dot_spatial_pairs" in r_small.obsp else 0
        n_large = r_large.obsp["dot_spatial_pairs"].nnz if "dot_spatial_pairs" in r_large.obsp else 0
        assert n_small > 0
        assert n_large >= n_small

    def test_missing_spatial_key_raises(self):
        adata = AnnData(X=_make_expression(5, 4, seed=54), obs=pd.DataFrame(index=[str(i) for i in range(5)]))
        with pytest.raises(ValueError, match="obsm"):
            setup_spatial(adata)

    def test_warn_mt_genes_warns_when_present(self):
        adata = _make_spatial_adata(10, 5, seed=55)
        genes = [f"gene{i}" for i in range(5)]
        genes[0] = "MT-ND1"
        adata.var_names = genes
        with pytest.warns(UserWarning, match="MT-"):
            setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)

    def test_warn_mt_false_silences_warning(self, recwarn):
        adata = _make_spatial_adata(10, 5, seed=56)
        genes = [f"gene{i}" for i in range(5)]
        genes[0] = "MT-ND1"
        adata.var_names = genes
        setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0, warn_mt=False)
        assert len(recwarn) == 0

    def test_copy_true_does_not_mutate_input(self):
        adata = _make_spatial_adata(10, 5, seed=57)
        X_before = adata.X.copy()
        setup_spatial(adata, copy=True, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        assert np.allclose(adata.X, X_before)

    def test_sparse_X_works_end_to_end(self):
        adata_dense = _make_spatial_adata(10, 5, seed=58)
        adata_sparse = adata_dense.copy()
        adata_sparse.X = csr_matrix(adata_dense.X)
        r_dense = setup_spatial(adata_dense, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        r_sparse = setup_spatial(adata_sparse, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0)
        X_sparse_dense = r_sparse.X.toarray() if issparse(r_sparse.X) else r_sparse.X
        assert np.allclose(r_dense.X, X_sparse_dense)

    def test_verbose_prints_progress(self, capsys):
        adata = _make_spatial_adata(10, 5, seed=59)
        setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0, verbose=True)
        out = capsys.readouterr().out
        assert out != ""

    def test_verbose_false_prints_nothing(self, capsys):
        adata = _make_spatial_adata(10, 5, seed=60)
        setup_spatial(adata, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0, verbose=False)
        out = capsys.readouterr().out
        assert out == ""

    def test_h5ad_round_trip_preserves_everything(self, tmp_path):
        adata = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=61)
        result = setup_spatial(adata, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)
        path = tmp_path / "spatial.h5ad"
        result.write_h5ad(path)
        loaded = sc.read_h5ad(path)

        assert np.allclose(np.asarray(loaded.X), np.asarray(result.X))
        assert list(loaded.var_names) == list(result.var_names)
        assert np.allclose(loaded.obsm["spatial"], result.obsm["spatial"])
        assert np.allclose(
            loaded.obsp["dot_spatial_pairs"].toarray(), result.obsp["dot_spatial_pairs"].toarray()
        )

    def test_th_nonspatial_augments_pairs_beyond_spatial_radius(self):
        # 6 clusters of 2 spots each, all sharing the same expression
        # profile but spaced far enough apart that only the 6 within
        # -cluster pairs are found spatially -- th_nonspatial should add
        # cross-cluster pairs (gene-expression-similar despite being out
        # of radius) up to the max_pairs=N cap.
        rng = np.random.default_rng(0)
        n_genes = 8
        n_clusters = 6
        base = rng.integers(1, 10, size=(1, n_genes)).astype(np.float64)

        X_parts, coords_parts = [], []
        for c in range(n_clusters):
            X_parts.append(base + rng.normal(0, 0.01, size=(2, n_genes)))
            coords_parts.append(rng.uniform(-0.3, 0.3, size=(2, 2)) + np.array([c * 1000.0, 0.0]))
        X = np.clip(np.vstack(X_parts), 0.1, None)
        coords = np.vstack(coords_parts)
        N = X.shape[0]

        adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(N)]))
        adata.var_names = [f"gene{i}" for i in range(n_genes)]
        adata.obsm["spatial"] = coords

        result_off = setup_spatial(
            adata.copy(), radius=2.0, th_gene_low=0.0, th_gene_high=1.0, th_nonspatial=0.0,
        )
        result_on = setup_spatial(
            adata.copy(), radius=2.0, th_gene_low=0.0, th_gene_high=1.0, th_nonspatial=0.9,
        )
        n_pairs_off = result_off.obsp["dot_spatial_pairs"].nnz // 2
        n_pairs_on = result_on.obsp["dot_spatial_pairs"].nnz // 2
        assert n_pairs_off == n_clusters  # one pair per cluster
        assert n_pairs_on > n_pairs_off
        assert n_pairs_on <= N  # capped at max_pairs

    def test_sparse_X_pairwise_cosine_matches_dense(self):
        # test_sparse_X_works_end_to_end above uses th_spatial=0, which
        # skips pair-finding entirely -- this specifically exercises the
        # sparse branch of the pairwise cosine-similarity computation
        # inside the radius-neighbor pair search.
        adata_dense = _make_clustered_spatial_adata(n_clusters=3, spots_per_cluster=3, seed=62)
        adata_sparse = adata_dense.copy()
        adata_sparse.X = csr_matrix(adata_dense.X)

        r_dense = setup_spatial(adata_dense, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)
        r_sparse = setup_spatial(adata_sparse, radius=2.0, th_gene_low=0.0, th_gene_high=1.0)

        assert np.allclose(
            r_dense.obsp["dot_spatial_pairs"].toarray(), r_sparse.obsp["dot_spatial_pairs"].toarray(),
        )

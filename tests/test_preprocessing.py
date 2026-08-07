import re

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from dotpy.preprocessing import _default_k_heuristic, check_subtype_consistency, kmeans_define_subtypes


def _make_expression(n_cells, n_genes, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 10, size=(n_cells, n_genes)).astype(np.float64)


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


class TestKmeansDefineSubtypes:
    def test_output_shape_and_name_format(self):
        X = _make_expression(60, 20, seed=0)
        annotations = np.array(["A"] * 30 + ["B"] * 30)
        labels = kmeans_define_subtypes(X, annotations, subcluster_size=3, random_state=0)
        assert labels.shape == (60,)
        for lab in labels:
            if lab is not None:
                assert isinstance(lab, str)
                major, idx = lab.rsplit("_", 1)
                assert major in ("A", "B")
                assert idx.isdigit()

    def test_min_frac_zero_drops_nothing(self):
        X = _make_expression(300, 20, seed=1)
        annotations = np.array(["A"] * 300)
        labels = kmeans_define_subtypes(X, annotations, random_state=0, min_frac=0.0)
        assert all(lab is not None for lab in labels)

    def test_min_frac_default_drops_small_distinct_subgroup(self):
        # 5 cells with a clearly shifted profile (1.67% of 300, under the
        # default min_frac=0.025) among 295 similar "background" cells.
        # Forcing K=2 makes the shifted group its own cluster, which
        # should then be dropped as noise while the background survives.
        background = _make_expression(295, 20, seed=12)
        rare = _make_expression(5, 20, seed=13)
        rare[:, :5] += 50  # shift a block of genes so it's clearly separable
        X = np.vstack([background, rare])
        annotations = np.array(["A"] * 300)
        with pytest.warns(UserWarning, match=r"Dropped \d+ cell"):
            labels = kmeans_define_subtypes(X, annotations, random_state=0, k_heuristic=lambda n: 2)
        assert sum(lab is not None for lab in labels[:295]) > 250
        assert all(lab is None for lab in labels[295:])

    def test_subcluster_size_caps_distinct_subtypes(self):
        # Natural K for n=1000 is ~7 (2*log(1000)-7); subcluster_size=3 must cap it.
        X = _make_expression(1000, 20, seed=2)
        annotations = np.array(["A"] * 1000)
        labels = kmeans_define_subtypes(X, annotations, subcluster_size=3, random_state=0)
        distinct = {lab for lab in labels if lab is not None}
        assert len(distinct) <= 3

    def test_k_heuristic_override_changes_subtype_count(self):
        # min_frac=0 isolates the k_heuristic wiring itself: without it,
        # forcing K=6 on unstructured data could legitimately have some of
        # those 6 clusters fall below min_frac and get dropped.
        X = _make_expression(300, 20, seed=3)
        annotations = np.array(["A"] * 300)
        subcluster_size = 10

        labels_default = kmeans_define_subtypes(
            X, annotations, random_state=0, min_frac=0.0, subcluster_size=subcluster_size
        )
        n_default = len({lab for lab in labels_default if lab is not None})
        expected_n_default = min(subcluster_size, max(1, int(np.round(_default_k_heuristic(300)))))
        assert n_default == expected_n_default

        labels_fixed = kmeans_define_subtypes(
            X, annotations, random_state=0, min_frac=0.0, k_heuristic=lambda n: 6
        )
        n_fixed = len({lab for lab in labels_fixed if lab is not None})
        assert n_fixed == 6

    def test_max_cells_per_type_caps_considered_cells(self):
        X = _make_expression(500, 20, seed=4)
        annotations = np.array(["A"] * 500)
        labels = kmeans_define_subtypes(X, annotations, random_state=0, max_cells_per_type=50)
        n_assigned = int(sum(lab is not None for lab in labels))
        assert n_assigned <= 50

    def test_custom_name_sep(self):
        X = _make_expression(300, 20, seed=5)
        annotations = np.array(["A"] * 300)
        labels = kmeans_define_subtypes(X, annotations, random_state=0, name_sep="::")
        non_none = [lab for lab in labels if lab is not None]
        assert len(non_none) > 0
        assert all(lab.startswith("A::") for lab in non_none)

    def test_single_cell_major_type_warns_and_unassigned(self):
        X = _make_expression(101, 20, seed=6)
        annotations = np.array(["A"] * 100 + ["B"] * 1)
        with pytest.warns(UserWarning, match="only 1 cell"):
            labels = kmeans_define_subtypes(X, annotations, random_state=0)
        assert labels[-1] is None

    def test_extreme_min_frac_forces_single_fallback_subtype(self):
        # K>=2 (forced via k_heuristic) means no single cluster can hold
        # >=99% of cells, so min_frac=0.99 reliably drops everything as
        # noise regardless of the actual data.
        X = _make_expression(300, 20, seed=7)
        annotations = np.array(["A"] * 300)
        with pytest.warns(UserWarning, match="dropped as noise"):
            labels = kmeans_define_subtypes(
                X, annotations, random_state=0, min_frac=0.99, k_heuristic=lambda n: 5
            )
        non_none = [lab for lab in labels if lab is not None]
        assert len(non_none) == 300
        assert set(non_none) == {"A_0"}

    def test_few_cells_get_single_subtype_no_clustering(self):
        X = _make_expression(5, 20, seed=8)
        annotations = np.array(["A"] * 5)
        labels = kmeans_define_subtypes(X, annotations, random_state=0)
        assert list(labels) == ["A_0"] * 5

    def test_reproducible_with_fixed_random_state(self):
        X = _make_expression(300, 20, seed=9)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        labels1 = kmeans_define_subtypes(X, annotations, random_state=42)
        labels2 = kmeans_define_subtypes(X, annotations, random_state=42)
        assert list(labels1) == list(labels2)

    def test_sparse_and_dense_input_agree(self):
        X_dense = _make_expression(300, 20, seed=10)
        X_sparse = csr_matrix(X_dense)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        labels_dense = kmeans_define_subtypes(X_dense, annotations, random_state=0)
        labels_sparse = kmeans_define_subtypes(X_sparse, annotations, random_state=0)
        assert list(labels_dense) == list(labels_sparse)

    def test_gene_selection_path_with_many_genes(self):
        # >500 genes routes through _select_kmeans_genes; two major types
        # so it actually compares one against the other, not the trivial
        # single-type shortcut.
        X = _make_expression(200, 600, seed=11)
        annotations = np.array(["A"] * 100 + ["B"] * 100)
        labels = kmeans_define_subtypes(X, annotations, random_state=0)
        assert len(labels) == 200
        assert any(lab is not None for lab in labels)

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
        # with a warning). C: few cells, naturally yields K<=1.
        X_a = _make_expression(300, 20, seed=14)
        X_b = _make_expression(1, 20, seed=15)
        X_c = _make_expression(5, 20, seed=16)
        X = np.vstack([X_a, X_b, X_c])
        annotations = np.array(["A"] * 300 + ["B"] * 1 + ["C"] * 5)

        with pytest.warns(UserWarning, match="only 1 cell"):
            labels = kmeans_define_subtypes(X, annotations, random_state=0)

        assert any(lab is not None and lab.startswith("A_") for lab in labels[:300])
        assert labels[300] is None
        assert list(labels[301:]) == ["C_0"] * 5

    def test_all_major_types_too_small_returns_all_none(self):
        X = _make_expression(2, 20, seed=17)
        annotations = np.array(["A", "B"])
        with pytest.warns(UserWarning):
            labels = kmeans_define_subtypes(X, annotations, random_state=0)
        assert list(labels) == [None, None]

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

"""
Equivalence tests between legacy internals and their public
replacements.

Temporary: this file exists only to verify the refactor preserves prior
behavior. Delete each class alongside the legacy function it compares
against once that function is removed.
"""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse

from dotpy.preprocessing import (
    _aggregate_reference,
    _default_k_heuristic,
    _get_de_genes_r_style,
    kmeans_define_subtypes,
    select_de_genes,
    setup_reference,
    summarize_subtypes,
)


def _make_expression(n_cells, n_genes, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 10, size=(n_cells, n_genes)).astype(np.float64)


def _run_both_pipelines(X, annotations, cluster_size, th_inner_logfold=0.75, random_state=0):
    # min_frac=0.025, the default k_heuristic, and max_cells_per_type=10000
    # mirror _aggregate_reference's own hardcoded values, since it has no
    # parameters for any of them.
    old = _aggregate_reference(
        X, annotations, cluster_size=cluster_size,
        th_inner_logfold=th_inner_logfold, random_state=random_state,
    )
    labels = kmeans_define_subtypes(
        X, annotations, subcluster_size=cluster_size, th_inner_logfold=th_inner_logfold,
        min_frac=0.025, k_heuristic=_default_k_heuristic, max_cells_per_type=10000,
        random_state=random_state,
    )
    new = summarize_subtypes(X, labels)
    return old, new


def _sorted_rows(matrix):
    arr = matrix.toarray() if issparse(matrix) else np.asarray(matrix)
    return np.array(sorted(arr.tolist()))


def _assert_centroids_match(old_centroids, new_centroids):
    old_sorted = _sorted_rows(old_centroids)
    new_sorted = _sorted_rows(new_centroids)
    assert old_sorted.shape == new_sorted.shape
    assert np.allclose(old_sorted, new_sorted)


class TestKmeansPipelineMatchesLegacyAggregateReference:
    def test_basic_multi_major_type_equivalence(self):
        X = _make_expression(600, 20, seed=100)
        annotations = np.array(["A"] * 300 + ["B"] * 300)
        old, new = _run_both_pipelines(X, annotations, cluster_size=5, random_state=0)

        assert set(old["major_ratios"].keys()) == set(new["ratios"].keys())
        for ct in old["major_ratios"]:
            assert old["major_ratios"][ct] == pytest.approx(new["ratios"][ct])

        for ct in old["clusters"]:
            old_count = len(old["clusters"][ct])
            new_count = int((new["hierarchy"]["major"] == ct).sum())
            assert old_count == new_count

        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_k_leq_1_shortcut_equivalence(self):
        X = _make_expression(5, 20, seed=101)
        annotations = np.array(["A"] * 5)
        old, new = _run_both_pipelines(X, annotations, cluster_size=10, random_state=0)

        assert len(old["clusters"]["A"]) == 1
        assert len(new["hierarchy"]) == 1
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_single_cell_major_type_excluded_equivalently(self):
        X_a = _make_expression(300, 20, seed=102)
        X_b = _make_expression(1, 20, seed=103)
        X = np.vstack([X_a, X_b])
        annotations = np.array(["A"] * 300 + ["B"] * 1)

        with pytest.warns(UserWarning, match="only 1 cell"):
            old, new = _run_both_pipelines(X, annotations, cluster_size=5, random_state=0)

        assert "B" not in old["clusters"]
        assert "B" not in new["ratios"]
        assert set(old["major_ratios"].keys()) == set(new["ratios"].keys())
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_min_frac_noise_dropping_equivalence(self):
        # Same construction as kmeans_define_subtypes's own
        # test_min_frac_default_drops_small_distinct_subgroup: both paths
        # use the same default heuristic and the same min_frac=0.025, so
        # they should isolate and drop the same rare group identically.
        background = _make_expression(295, 20, seed=104)
        rare = _make_expression(5, 20, seed=105)
        rare[:, :5] += 50
        X = np.vstack([background, rare])
        annotations = np.array(["A"] * 300)

        with pytest.warns(UserWarning, match=r"Dropped \d+ cell"):
            old, new = _run_both_pipelines(X, annotations, cluster_size=10, random_state=0)

        assert len(old["clusters"]["A"]) == len(new["hierarchy"])
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_subcluster_size_capping_equivalence(self):
        X = _make_expression(1000, 20, seed=106)
        annotations = np.array(["A"] * 1000)
        old, new = _run_both_pipelines(X, annotations, cluster_size=3, random_state=0)

        assert len(old["clusters"]["A"]) <= 3
        assert len(old["clusters"]["A"]) == len(new["hierarchy"])
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_gene_selection_routing_equivalence(self):
        # >500 genes routes both paths through _select_kmeans_genes before
        # clustering.
        X_a = _make_expression(100, 600, seed=107)
        X_a[:, :50] += 20
        X_b = _make_expression(100, 600, seed=108)
        X = np.vstack([X_a, X_b])
        annotations = np.array(["A"] * 100 + ["B"] * 100)
        old, new = _run_both_pipelines(X, annotations, cluster_size=5, random_state=0)

        assert set(old["major_ratios"].keys()) == set(new["ratios"].keys())
        for ct in old["major_ratios"]:
            assert old["major_ratios"][ct] == pytest.approx(new["ratios"][ct])
        total_old = sum(len(v) for v in old["clusters"].values())
        assert total_old == len(new["hierarchy"])
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_basic_equivalence_holds_for_sparse_X(self):
        X_dense = _make_expression(300, 20, seed=109)
        X_sparse = csr_matrix(X_dense)
        annotations = np.array(["A"] * 150 + ["B"] * 150)
        old, new = _run_both_pipelines(X_sparse, annotations, cluster_size=4, random_state=0)

        assert set(old["major_ratios"].keys()) == set(new["ratios"].keys())
        _assert_centroids_match(old["sub_centroids"], new["centroids"])

    def test_multiple_branches_equivalence_in_one_call(self):
        # A: normal clustering. B: single cell, excluded. C: few cells,
        # yields K<=1. Exercises all three branches in one comparison.
        X_a = _make_expression(300, 20, seed=110)
        X_b = _make_expression(1, 20, seed=111)
        X_c = _make_expression(5, 20, seed=112)
        X = np.vstack([X_a, X_b, X_c])
        annotations = np.array(["A"] * 300 + ["B"] * 1 + ["C"] * 5)

        with pytest.warns(UserWarning, match="only 1 cell"):
            old, new = _run_both_pipelines(X, annotations, cluster_size=5, random_state=0)

        assert "B" not in old["clusters"]
        assert "B" not in new["ratios"]
        assert set(old["major_ratios"].keys()) == set(new["ratios"].keys())
        for ct in old["major_ratios"]:
            old_count = len(old["clusters"][ct])
            new_count = int((new["hierarchy"]["major"] == ct).sum())
            assert old_count == new_count
        _assert_centroids_match(old["sub_centroids"], new["centroids"])


class TestSelectDeGenesMatchesLegacy:
    def test_real_ranking_case_matches_dense(self):
        centroids = _make_expression(6, 50, seed=200)
        old = _get_de_genes_r_style(centroids, max_genes=10)
        new = select_de_genes(centroids, max_genes=10, method="logfc_rank")
        assert np.array_equal(old, new)

    def test_passthrough_case_matches(self):
        centroids = _make_expression(6, 8, seed=201)
        old = _get_de_genes_r_style(centroids, max_genes=10)
        new = select_de_genes(centroids, max_genes=10, method="logfc_rank")
        assert np.array_equal(old, new)

    def test_real_ranking_case_matches_sparse(self):
        centroids_dense = _make_expression(6, 50, seed=202)
        centroids_sparse = csr_matrix(centroids_dense)
        old = _get_de_genes_r_style(centroids_sparse, max_genes=10)
        new = select_de_genes(centroids_sparse, max_genes=10, method="logfc_rank")
        assert np.array_equal(old, new)


def _old_setup_reference(adata, cell_type_key, subcluster_size=10, max_genes=5000, th_inner_logfold=0.75, random_state=0):
    # Reconstructs the pre-refactor setup_reference()'s core computation
    # (aggregation + DE gene selection + dict assembly) directly from the
    # still-present legacy building blocks, for comparison against the
    # real, current setup_reference().
    X = adata.X
    annotations = adata.obs[cell_type_key].values.astype(str)
    genes = adata.var_names.values

    ref_agg = _aggregate_reference(
        X=X, annotations=annotations, cluster_size=subcluster_size,
        th_inner_logfold=th_inner_logfold, random_state=random_state,
    )
    de_genes = _get_de_genes_r_style(centroids=ref_agg['sub_centroids'], max_genes=max_genes)
    X_subset = ref_agg['sub_centroids'][:, de_genes]
    return {
        'X_sparse': X_subset,
        'clusters': ref_agg['clusters'],
        'ratios': ref_agg['major_ratios'],
        'genes': genes[de_genes],
    }


def _make_ref_adata(X, cell_type):
    obs = pd.DataFrame({"cell_type": cell_type})
    var = pd.DataFrame(index=[f"gene{i}" for i in range(X.shape[1])])
    return AnnData(X=X, obs=obs, var=var)


class TestSetupReferenceMatchesLegacy:
    def test_basic_equivalence(self):
        X = _make_expression(600, 20, seed=300)
        adata = _make_ref_adata(X, ["A"] * 300 + ["B"] * 300)

        old = _old_setup_reference(adata, "cell_type", subcluster_size=5, random_state=0)
        new = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=5, random_state=0, max_input_genes=100,
        )

        assert set(old["ratios"].keys()) == set(new.uns["ratios"].keys())
        for ct in old["ratios"]:
            assert old["ratios"][ct] == pytest.approx(new.uns["ratios"][ct])

        coarsest_key = new.obs.columns[0]
        for ct in old["clusters"]:
            old_count = len(old["clusters"][ct])
            new_count = int((new.obs[coarsest_key] == ct).sum())
            assert old_count == new_count

        assert list(old["genes"]) == list(new.var_names)
        _assert_centroids_match(old["X_sparse"], new.X)

    def test_max_genes_threading_equivalence(self):
        X_a = _make_expression(100, 600, seed=301)
        X_a[:, :50] += 20
        X_b = _make_expression(100, 600, seed=302)
        X = np.vstack([X_a, X_b])
        adata = _make_ref_adata(X, ["A"] * 100 + ["B"] * 100)

        old = _old_setup_reference(adata, "cell_type", subcluster_size=5, max_genes=50, random_state=0)
        new = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=5, max_genes=50,
            random_state=0, max_input_genes=1000,
        )

        assert len(old["genes"]) == 50
        assert new.shape[1] == 50
        assert list(old["genes"]) == list(new.var_names)
        _assert_centroids_match(old["X_sparse"], new.X)

    def test_sparse_X_equivalence(self):
        X_dense = _make_expression(300, 20, seed=303)
        X_sparse = csr_matrix(X_dense)
        adata = _make_ref_adata(X_sparse, ["A"] * 150 + ["B"] * 150)

        old = _old_setup_reference(adata, "cell_type", subcluster_size=4, random_state=0)
        new = setup_reference(
            adata, cell_type_key="cell_type", subcluster_size=4, random_state=0, max_input_genes=100,
        )

        assert list(old["genes"]) == list(new.var_names)
        _assert_centroids_match(old["X_sparse"], new.X)

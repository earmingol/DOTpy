import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import triu

from dotpy.core import DOT, _coarsest_clusters, _ref_to_anndata, _spatial_to_anndata
from dotpy.preprocessing import setup_reference, setup_spatial
from _helpers import (
    _make_clustered_spatial_adata,
    _make_expression,
    _make_ref_adata,
    _make_spatial_adata,
)


def _ref_dict_from_adata(ref_adata):
    """Convert a real setup_reference() AnnData output into the legacy dict shape DOT still accepts."""
    coarsest_key = ref_adata.uns["level_keys"][0]
    labels = ref_adata.obs[coarsest_key].values
    clusters = {ct: np.where(labels == ct)[0] for ct in pd.unique(labels)}
    return {
        "X_sparse": ref_adata.X,
        "clusters": clusters,
        "ratios": dict(ref_adata.uns["ratios"]),
        "genes": ref_adata.var_names.values,
    }


def _spatial_dict_from_adata(spatial_adata):
    """Convert a real setup_spatial() AnnData output into the legacy dict shape DOT still accepts."""
    d = {
        "X_sparse": spatial_adata.X,
        "coords": spatial_adata.obsm["spatial"],
        "genes": spatial_adata.var_names.values,
    }
    if "dot_spatial_pairs" in spatial_adata.obsp:
        mat = triu(spatial_adata.obsp["dot_spatial_pairs"], k=1).tocoo()
        d["pairs"] = {"i": mat.row, "j": mat.col, "w": mat.data}
    return d


def _make_dot_inputs(n_cells=60, n_spots=20, n_genes=10, seed=0, with_pairs=False):
    """Build a small, real ref/spatial AnnData pair via setup_reference()/setup_spatial(), suitable for DOT()."""
    obs = pd.DataFrame({"cell_type": ["A"] * (n_cells // 2) + ["B"] * (n_cells // 2)})
    ref_input = _make_ref_adata(obs, n_genes=n_genes, seed=seed)
    ref_adata = setup_reference(
        ref_input, cell_type_key="cell_type", subcluster_size=3,
        random_state=0, max_input_genes=100,
    )

    if with_pairs:
        spots_per_cluster = max(2, n_spots // 4)
        spatial_input = _make_clustered_spatial_adata(
            n_clusters=4, spots_per_cluster=spots_per_cluster, n_genes=n_genes, seed=seed,
        )
        spatial_adata = setup_spatial(
            spatial_input, radius=2.0, th_gene_low=0.0, th_gene_high=1.0,
        )
    else:
        spatial_input = _make_spatial_adata(n_spots, n_genes, seed=seed)
        spatial_adata = setup_spatial(
            spatial_input, th_spatial=0, th_gene_low=0.0, th_gene_high=1.0,
        )

    return ref_adata, spatial_adata


class TestRefToAnnData:
    def test_anndata_passthrough_is_identity(self):
        ref_adata, _ = _make_dot_inputs()
        result = _ref_to_anndata(ref_adata)
        assert result is ref_adata

    def test_dict_input_converts_correctly(self):
        ref_adata, _ = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        with pytest.warns(FutureWarning, match="deprecated"):
            result = _ref_to_anndata(ref_dict)

        assert isinstance(result, AnnData)
        assert result.uns["level_keys"] == ["major"]
        assert np.allclose(np.asarray(result.X), np.asarray(ref_adata.X))
        assert list(result.var_names) == list(ref_adata.var_names)
        assert dict(result.uns["ratios"]) == dict(ref_adata.uns["ratios"])

        expected_major = ref_adata.obs[ref_adata.uns["level_keys"][0]].values
        assert list(result.obs["major"]) == list(expected_major)

    def test_dict_input_raises_exactly_one_warning(self, recwarn):
        ref_adata, _ = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        _ref_to_anndata(ref_dict)
        future_warnings = [w for w in recwarn if issubclass(w.category, FutureWarning)]
        assert len(future_warnings) == 1

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError, match="ref must be"):
            _ref_to_anndata([1, 2, 3])


class TestSpatialToAnnData:
    def test_anndata_passthrough_is_identity(self):
        _, spatial_adata = _make_dot_inputs()
        result = _spatial_to_anndata(spatial_adata)
        assert result is spatial_adata

    def test_dict_input_converts_correctly_without_pairs(self):
        _, spatial_adata = _make_dot_inputs(with_pairs=False)
        spatial_dict = _spatial_dict_from_adata(spatial_adata)
        with pytest.warns(FutureWarning, match="deprecated"):
            result = _spatial_to_anndata(spatial_dict)

        assert isinstance(result, AnnData)
        assert np.allclose(np.asarray(result.X), np.asarray(spatial_adata.X))
        assert list(result.var_names) == list(spatial_adata.var_names)
        assert np.allclose(result.obsm["spatial"], spatial_adata.obsm["spatial"])
        assert "dot_spatial_pairs" not in result.obsp

    def test_dict_input_converts_correctly_with_pairs(self):
        _, spatial_adata = _make_dot_inputs(with_pairs=True)
        assert "dot_spatial_pairs" in spatial_adata.obsp  # sanity check on the fixture itself

        spatial_dict = _spatial_dict_from_adata(spatial_adata)
        with pytest.warns(FutureWarning, match="deprecated"):
            result = _spatial_to_anndata(spatial_dict)

        assert "dot_spatial_pairs" in result.obsp
        assert np.allclose(
            result.obsp["dot_spatial_pairs"].toarray(),
            spatial_adata.obsp["dot_spatial_pairs"].toarray(),
        )

    def test_dict_input_raises_exactly_one_warning(self, recwarn):
        _, spatial_adata = _make_dot_inputs()
        spatial_dict = _spatial_dict_from_adata(spatial_adata)
        _spatial_to_anndata(spatial_dict)
        future_warnings = [w for w in recwarn if issubclass(w.category, FutureWarning)]
        assert len(future_warnings) == 1

    def test_invalid_type_raises(self):
        with pytest.raises(TypeError, match="spatial must be"):
            _spatial_to_anndata(42)


class TestCoarsestClusters:
    def test_groups_by_coarsest_level(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B", "B"],
            "subtype": ["A_0", "A_1", "B_0", "B_0", "B_1"],
        })
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(5, 4, seed=0), obs=obs)
        adata.uns["level_keys"] = ["major", "subtype"]

        result = _coarsest_clusters(adata)
        assert set(result.keys()) == {"A", "B"}
        assert sorted(result["A"].tolist()) == [0, 1]
        assert sorted(result["B"].tolist()) == [2, 3, 4]

    def test_single_level_hierarchy(self):
        obs = pd.DataFrame({"major": ["A", "B", "A"]})
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(3, 4, seed=1), obs=obs)
        adata.uns["level_keys"] = ["major"]

        result = _coarsest_clusters(adata)
        assert sorted(result["A"].tolist()) == [0, 2]
        assert sorted(result["B"].tolist()) == [1]


class TestDOTInit:
    def test_anndata_inputs_produce_anndata_attributes(self, recwarn):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)

        assert isinstance(dot.ref, AnnData)
        assert isinstance(dot.spatial, AnnData)
        future_warnings = [w for w in recwarn if issubclass(w.category, FutureWarning)]
        assert len(future_warnings) == 0

    def test_dict_inputs_raise_two_future_warnings(self, recwarn):
        ref_adata, spatial_adata = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        spatial_dict = _spatial_dict_from_adata(spatial_adata)
        DOT(spatial=spatial_dict, ref=ref_dict, ls_solution=False)

        future_warnings = [w for w in recwarn if issubclass(w.category, FutureWarning)]
        assert len(future_warnings) == 2

    def test_mixed_inputs_raise_one_future_warning(self, recwarn):
        ref_adata, spatial_adata = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        DOT(spatial=spatial_adata, ref=ref_dict, ls_solution=False)

        future_warnings = [w for w in recwarn if issubclass(w.category, FutureWarning)]
        assert len(future_warnings) == 1

    def test_no_common_genes_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        spatial_adata = spatial_adata.copy()
        spatial_adata.var_names = [f"other_gene{i}" for i in range(spatial_adata.n_vars)]
        with pytest.raises(ValueError, match="No common genes"):
            DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)

    def test_invalid_ref_type_raises(self):
        _, spatial_adata = _make_dot_inputs()
        with pytest.raises(TypeError, match="ref must be"):
            DOT(spatial=spatial_adata, ref="not valid", ls_solution=False)

    def test_device_defaults_to_cpu(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        assert dot.device == "cpu"

    def test_ls_solution_true_populates_solution(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=True)
        assert dot.solution is not None
        assert dot.solution.shape == (dot.ref.n_obs, dot.spatial.n_obs)

    def test_ls_solution_false_leaves_solution_none(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        assert dot.solution is None

    def test_get_cell_types_returns_major_labels(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        assert set(dot.get_cell_types()) == {"A", "B"}

    def test_gene_alignment_keeps_only_common_genes_in_order(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        common = np.intersect1d(np.asarray(ref_adata.var_names), np.asarray(spatial_adata.var_names))
        assert list(dot.ref.var_names) == list(common)
        assert list(dot.spatial.var_names) == list(common)


class TestDOTFitOutputFormat:
    """
    Checks that fit() runs and produces correctly-shaped, correctly
    normalized output for both input paths. Does not check numerical
    correctness of the deconvolution result itself (convergence quality,
    loss-term correctness)
    """

    def test_fit_runs_and_produces_correctly_shaped_weights(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        weights = dot.get_weights()
        assert weights.shape == (spatial_adata.n_obs, len(dot.get_cell_types()))

    def test_get_weights_normalizes_rows_to_one(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        weights = dot.get_weights(normalize=True)
        row_sums = weights.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-3)

    def test_get_weights_before_fit_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        with pytest.raises(ValueError, match="Not fitted"):
            dot.get_weights()

    def test_fit_with_spatial_pairs_runs(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)
        assert dot.get_weights().shape[0] == spatial_adata.n_obs

    def test_dict_and_anndata_inputs_produce_matching_weights(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        spatial_dict = _spatial_dict_from_adata(spatial_adata)

        dot_adata = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_adata.fit(iterations=5, verbose=False)

        with pytest.warns(FutureWarning, match="deprecated"):
            dot_dict = DOT(spatial=spatial_dict, ref=ref_dict, device="cpu")
        dot_dict.fit(iterations=5, verbose=False)

        assert np.allclose(dot_adata.get_weights(), dot_dict.get_weights())

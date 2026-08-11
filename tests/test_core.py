import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from scipy.sparse import csr_matrix, issparse, triu

from dotpy.core import (
    DOT,
    MODE_PRESETS,
    _clusters_at_level,
    _default_weights_to_lambdas,
    _ref_to_anndata,
    _resolve_lambdas,
    _safe_log2,
    _spatial_to_anndata,
    _sqrt_env,
    _sqrt_env_grad,
    _validate_weights,
)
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


class TestClustersAtLevel:
    def test_defaults_to_coarsest_level(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B", "B"],
            "subtype": ["A_0", "A_1", "B_0", "B_0", "B_1"],
        })
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(5, 4, seed=0), obs=obs)
        adata.uns["level_keys"] = ["major", "subtype"]

        result = _clusters_at_level(adata)
        assert set(result.keys()) == {"A", "B"}
        assert sorted(result["A"].tolist()) == [0, 1]
        assert sorted(result["B"].tolist()) == [2, 3, 4]

    def test_groups_by_explicit_finer_level(self):
        obs = pd.DataFrame({
            "major": ["A", "A", "B", "B", "B"],
            "subtype": ["A_0", "A_1", "B_0", "B_0", "B_1"],
        })
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(5, 4, seed=0), obs=obs)
        adata.uns["level_keys"] = ["major", "subtype"]

        result = _clusters_at_level(adata, level="subtype")
        assert set(result.keys()) == {"A_0", "A_1", "B_0", "B_1"}
        assert sorted(result["B_0"].tolist()) == [2, 3]

    def test_single_level_hierarchy(self):
        obs = pd.DataFrame({"major": ["A", "B", "A"]})
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(3, 4, seed=1), obs=obs)
        adata.uns["level_keys"] = ["major"]

        result = _clusters_at_level(adata)
        assert sorted(result["A"].tolist()) == [0, 2]
        assert sorted(result["B"].tolist()) == [1]

    def test_invalid_level_raises(self):
        obs = pd.DataFrame({"major": ["A", "B", "A"]})
        obs.index = obs.index.astype(str)
        adata = AnnData(X=_make_expression(3, 4, seed=2), obs=obs)
        adata.uns["level_keys"] = ["major"]

        with pytest.raises(ValueError, match="level must be one of"):
            _clusters_at_level(adata, level="bogus")


class TestSafeLog2:
    """Pins _safe_log2 to R's safelog2 boundary values."""

    def test_zero_maps_to_minus_20(self):
        out = _safe_log2(torch.tensor([0.0]))
        assert out.item() == pytest.approx(-20.0)

    def test_negative_maps_to_zero(self):
        out = _safe_log2(torch.tensor([-1.0, -100.0]))
        assert out.tolist() == pytest.approx([0.0, 0.0])

    def test_positive_inf_maps_to_minus_20(self):
        out = _safe_log2(torch.tensor([float("inf")]))
        assert out.item() == pytest.approx(-20.0)

    def test_normal_positive_values_match_log2_exactly(self):
        out = _safe_log2(torch.tensor([1.0, 2.0, 4.0, 0.5]))
        assert out.tolist() == pytest.approx([0.0, 1.0, 2.0, -1.0])

    def test_matches_r_safelog2_on_a_mixed_vector(self):
        # Same vector run through R's safelog2 by hand: log2(0)->-20,
        # log2(-1)->0 (NaN->0), log2(4)=2, log2(1)=0.
        out = _safe_log2(torch.tensor([0.0, -1.0, 4.0, 1.0]))
        assert out.tolist() == pytest.approx([-20.0, 0.0, 2.0, 0.0])


class TestSqrtEnv:
    """Pins _sqrt_env/_sqrt_env_grad's piecewise linear/sqrt envelope."""

    _THRESHOLD = 4e-4

    def test_below_threshold_matches_linear_formula(self):
        v = torch.tensor([0.0, 1e-4])
        out = _sqrt_env(v)
        assert out.tolist() == pytest.approx([0.01, 0.0125])

    def test_at_or_above_threshold_matches_sqrt(self):
        v = torch.tensor([self._THRESHOLD, 1.0, 4.0])
        out = _sqrt_env(v)
        assert out.tolist() == pytest.approx([0.02, 1.0, 2.0])

    def test_continuous_at_threshold_boundary(self):
        just_below = _sqrt_env(torch.tensor([self._THRESHOLD - 1e-8]))
        at_threshold = _sqrt_env(torch.tensor([self._THRESHOLD]))
        assert just_below.item() == pytest.approx(at_threshold.item(), abs=1e-5)

    def test_grad_below_threshold_is_constant_slope(self):
        v = torch.tensor([0.0, 1e-4])
        out = _sqrt_env_grad(v)
        assert out.tolist() == pytest.approx([25.0, 25.0])

    def test_grad_at_or_above_threshold_matches_derivative_formula(self):
        v = torch.tensor([1.0, 4.0])
        out = _sqrt_env_grad(v)
        assert out.tolist() == pytest.approx([0.5, 0.25], abs=1e-5)

    def test_grad_at_threshold_is_25(self):
        # The envelope is constructed so the linear piece is exactly
        # tangent to sqrt at the boundary: 0.5/sqrt(4e-4) = 25.0, matching
        # the linear slope. Checked directly, not via finite differences,
        # since a finite-difference window straddling this exact point
        # picks up sqrt's curvature rather than the pointwise derivative.
        out = _sqrt_env_grad(torch.tensor([self._THRESHOLD]))
        assert out.item() == pytest.approx(25.0)

    def test_grad_matches_finite_difference_of_sqrt_env(self):
        eps = 1e-4
        for v0 in [0.0, 1e-4, 0.01, 1.0, 4.0]:
            v = torch.tensor([v0])
            numerical = (_sqrt_env(v + eps) - _sqrt_env(v - eps)) / (2 * eps)
            analytical = _sqrt_env_grad(v)
            assert numerical.item() == pytest.approx(analytical.item(), abs=1e-2)


class TestValidateWeights:
    def test_all_valid_does_not_raise(self):
        _validate_weights(1.0, 1.0, 0.01, 0.0, 0.6, 0.0)  # no raise

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError, match="gene_weight must be >= 0"):
            _validate_weights(-1.0, 1.0, 0.01, 0.0, 0.6, 0.0)

    def test_all_zero_raises(self):
        with pytest.raises(ValueError, match="must be > 0"):
            _validate_weights(0.0, 0.0, 0.0, 0.0, 0.6, 0.0)

    def test_sparsity_coef_above_one_raises(self):
        with pytest.raises(ValueError, match="sparsity_coef must be in"):
            _validate_weights(1.0, 1.0, 0.01, 0.0, 1.5, 0.0)

    def test_sparsity_coef_below_zero_raises(self):
        with pytest.raises(ValueError, match="sparsity_coef must be in"):
            _validate_weights(1.0, 1.0, 0.01, 0.0, -0.1, 0.0)

    def test_sparsity_coef_boundary_values_do_not_raise(self):
        _validate_weights(1.0, 1.0, 0.01, 0.0, 0.0, 0.0)  # no raise
        _validate_weights(1.0, 1.0, 0.01, 0.0, 1.0, 0.0)  # no raise


class TestDefaultWeightsToLambdas:
    def test_matches_hand_computed_values(self):
        weights = {
            "gene_weight": 2.0, "spot_weight": 4.0, "spatial_weight": 3.0,
            "ratios_weight": 6.0, "sparsity_coef": 0.25, "cluster_weight": 5.0,
        }
        result = _default_weights_to_lambdas(
            weights, S=10, G=5, C=4, max_size=2, n_pairs=4, has_pairs=True,
        )
        assert result["l_a"] == pytest.approx(3.0)
        assert result["l_g"] == pytest.approx(4.0)
        assert result["l_i"] == pytest.approx(3.0)
        assert result["l_sp"] == pytest.approx(0.5)
        assert result["l_s"] == pytest.approx(3.75)
        assert result["l_c"] == pytest.approx(12.5)

    def test_has_pairs_false_gives_zero_l_s(self):
        weights = {
            "gene_weight": 1.0, "spot_weight": 1.0, "spatial_weight": 5.0,
            "ratios_weight": 0.0, "sparsity_coef": 0.5, "cluster_weight": 0.0,
        }
        result = _default_weights_to_lambdas(
            weights, S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
        )
        assert result["l_s"] == 0.0

    def test_sparsity_coef_extremes_fold_into_l_i(self):
        weights = {
            "gene_weight": 1.0, "spot_weight": 2.0, "spatial_weight": 0.0,
            "ratios_weight": 0.0, "sparsity_coef": 1.0, "cluster_weight": 0.0,
        }
        result = _default_weights_to_lambdas(
            weights, S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
        )
        assert result["l_i"] == pytest.approx(0.0)

        weights["sparsity_coef"] = 0.0
        result = _default_weights_to_lambdas(
            weights, S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
        )
        assert result["l_i"] == pytest.approx(2.0)


class TestResolveLambdas:
    _base_weights = {
        "gene_weight": 1.0, "spot_weight": 1.0, "spatial_weight": 0.01,
        "ratios_weight": 0.0, "sparsity_coef": 0.6, "cluster_weight": 0.0,
    }

    def test_no_override_returns_computed_lambdas(self):
        result = _resolve_lambdas(
            self._base_weights, None, _default_weights_to_lambdas,
            S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
        )
        expected = _default_weights_to_lambdas(
            self._base_weights, S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
        )
        assert result == expected

    def test_override_applies(self):
        result = _resolve_lambdas(
            self._base_weights, {"l_g": 99.0}, _default_weights_to_lambdas,
            S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
        )
        assert result["l_g"] == 99.0

    def test_unknown_lambda_key_raises(self):
        with pytest.raises(ValueError, match="unknown keys"):
            _resolve_lambdas(
                self._base_weights, {"l_x": 1.0}, _default_weights_to_lambdas,
                S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
            )

    def test_custom_callable_missing_key_raises(self):
        def incomplete(weights, *, S, G, C, max_size, n_pairs, has_pairs):
            return {"l_a": 0.0, "l_g": 0.0, "l_i": 0.0, "l_sp": 0.0, "l_c": 0.0}  # missing l_s

        with pytest.raises(ValueError, match="must return all of"):
            _resolve_lambdas(
                self._base_weights, None, incomplete,
                S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
            )

    def test_default_transform_no_pairs_does_not_warn(self, recwarn):
        result = _resolve_lambdas(
            self._base_weights, None, _default_weights_to_lambdas,
            S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
        )
        assert result["l_s"] == 0.0
        user_warnings = [w for w in recwarn if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 0

    def test_explicit_override_no_pairs_warns_and_zeroes(self):
        with pytest.warns(UserWarning, match="no spatial neighbour pairs"):
            result = _resolve_lambdas(
                self._base_weights, {"l_s": 5.0}, _default_weights_to_lambdas,
                S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
            )
        assert result["l_s"] == 0.0

    def test_noncompliant_custom_callable_no_pairs_warns_and_zeroes(self):
        def bad_transform(weights, *, S, G, C, max_size, n_pairs, has_pairs):
            return {"l_a": 0.0, "l_g": 0.0, "l_i": 0.0, "l_sp": 0.0, "l_c": 0.0, "l_s": 3.0}

        with pytest.warns(UserWarning, match="no spatial neighbour pairs"):
            result = _resolve_lambdas(
                self._base_weights, None, bad_transform,
                S=10, G=5, C=4, max_size=1, n_pairs=0, has_pairs=False,
            )
        assert result["l_s"] == 0.0

    def test_unknown_lambda_key_includes_l_c_in_valid_set(self):
        # Sanity check that l_c is a recognized override key now, not
        # rejected as unknown.
        result = _resolve_lambdas(
            self._base_weights, {"l_c": 7.0}, _default_weights_to_lambdas,
            S=10, G=5, C=4, max_size=1, n_pairs=4, has_pairs=True,
        )
        assert result["l_c"] == 7.0


class TestDOTOptConfig:
    def test_highres_default_weights_and_lambdas(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        w = dot.opt_config["weights"]
        assert w == {
            "gene_weight": 1.0, "spot_weight": 1.0, "spatial_weight": 0.01,
            "ratios_weight": 0.0, "sparsity_coef": 0.6, "cluster_weight": 0.0,
        }
        assert dot.opt_config["max_size"] == 1
        assert dot.opt_config["lambda_overrides"] == set()
        assert dot.opt_config["lambdas"]["l_c"] == 0.0

    def test_explicit_cluster_weight_overrides_preset(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, cluster_weight=2.0, ls_solution=False)
        assert dot.opt_config["weights"]["cluster_weight"] == 2.0

    def test_lowres_default_weights_and_lambdas(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, mode="lowres", ls_solution=False)
        w = dot.opt_config["weights"]
        assert w["spot_weight"] == 0.25
        assert w["sparsity_coef"] == 0.4
        assert dot.opt_config["max_size"] == 20

    def test_spot_weight_default_depends_on_resolved_max_size(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, mode="lowres", max_size=1, ls_solution=False)
        assert dot.opt_config["weights"]["spot_weight"] == 1.0

    def test_explicit_weight_overrides_preset(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, spatial_weight=0.5, ls_solution=False)
        assert dot.opt_config["weights"]["spatial_weight"] == 0.5

    def test_invalid_mode_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        with pytest.raises(ValueError, match="mode must be one of"):
            DOT(spatial=spatial_adata, ref=ref_adata, mode="bogus", ls_solution=False)

    def test_lambdas_override_tracked(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, lambdas={"l_g": 2.0}, ls_solution=False)
        assert dot.opt_config["lambdas"]["l_g"] == 2.0
        assert dot.opt_config["lambda_overrides"] == {"l_g"}

    def test_custom_weights_to_lambdas_used(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)

        def custom(weights, *, S, G, C, max_size, n_pairs, has_pairs):
            return {"l_a": 0.0, "l_g": 0.0, "l_i": 0.0, "l_sp": 0.0, "l_c": 0.0, "l_s": 0.0}

        dot = DOT(spatial=spatial_adata, ref=ref_adata, weights_to_lambdas=custom, ls_solution=False)
        assert dot.opt_config["lambdas"] == {
            "l_a": 0.0, "l_g": 0.0, "l_i": 0.0, "l_sp": 0.0, "l_c": 0.0, "l_s": 0.0,
        }

    def test_custom_weights_to_lambdas_missing_key_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)

        def incomplete(weights, *, S, G, C, max_size, n_pairs, has_pairs):
            return {"l_a": 0.0, "l_g": 0.0, "l_i": 0.0, "l_sp": 0.0}

        with pytest.raises(ValueError, match="must return all of"):
            DOT(spatial=spatial_adata, ref=ref_adata, weights_to_lambdas=incomplete, ls_solution=False)


class TestPrintConfig:
    def test_runs_without_error_and_prints_something(self, capsys):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        dot.print_config()
        out = capsys.readouterr().out
        assert out != ""

    def test_default_transform_shows_weight_param_column(self, capsys):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        dot.print_config()
        out = capsys.readouterr().out
        assert "weight param" in out
        assert "spot_weight * (1 - sparsity_coef)" in out
        assert "spot_weight * sparsity_coef" in out
        assert "cluster_weight" in out
        assert "l_c" in out

    def test_custom_transform_omits_weight_param_and_shows_disclaimer(self, capsys):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)

        def my_custom_transform(weights, *, S, G, C, max_size, n_pairs, has_pairs):
            return {"l_a": 0.1, "l_g": 1.5, "l_i": 0.3, "l_sp": 0.05, "l_c": 0.0, "l_s": 0.0}

        dot = DOT(
            spatial=spatial_adata, ref=ref_adata,
            weights_to_lambdas=my_custom_transform, ls_solution=False,
        )
        dot.print_config()
        out = capsys.readouterr().out
        assert "weight param" not in out
        assert "my_custom_transform" in out
        assert "not the default formula" in out

    def test_override_shows_user_set_note(self, capsys):
        ref_adata, spatial_adata = _make_dot_inputs(with_pairs=True)
        dot = DOT(spatial=spatial_adata, ref=ref_adata, lambdas={"l_g": 2.0}, ls_solution=False)
        dot.print_config()
        out = capsys.readouterr().out
        assert "user-set directly" in out
        assert "2.0000" in out

    def test_inactive_note_only_appears_for_l_s_without_pairs(self, capsys):
        ref_adata1, spatial_adata_no_pairs = _make_dot_inputs(with_pairs=False)
        dot_no_pairs = DOT(spatial=spatial_adata_no_pairs, ref=ref_adata1, ls_solution=False)
        dot_no_pairs.print_config()
        out_no_pairs = capsys.readouterr().out
        assert "inactive (no spatial pairs)" in out_no_pairs

        ref_adata2, spatial_adata_pairs = _make_dot_inputs(with_pairs=True)
        dot_pairs = DOT(spatial=spatial_adata_pairs, ref=ref_adata2, ls_solution=False)
        dot_pairs.print_config()
        out_pairs = capsys.readouterr().out
        assert "inactive" not in out_pairs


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

    def test_ls_solution_matches_between_sparse_and_dense_input(self):
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_dense = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        sol_dense = dot_dense._ls_solution()

        dot_sparse = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        dot_sparse.ref.X = csr_matrix(dot_sparse.ref.X)
        dot_sparse.spatial.X = csr_matrix(dot_sparse.spatial.X)
        sol_sparse = dot_sparse._ls_solution()

        assert np.allclose(sol_dense, sol_sparse)

    def test_get_cell_types_returns_major_labels(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        assert set(dot.get_cell_types()) == {"A", "B"}

    def test_get_cell_types_with_explicit_level_returns_finer_labels(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        _, finest_key = ref_adata.uns["level_keys"]
        fine_labels = dot.get_cell_types(level=finest_key)
        assert set(fine_labels) == set(ref_adata.obs[finest_key])

    def test_get_cell_types_invalid_level_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        with pytest.raises(ValueError, match="level must be one of"):
            dot.get_cell_types(level="bogus")

    def test_get_cell_types_returns_list_with_no_duplicates(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False)
        cell_types = dot.get_cell_types()
        assert isinstance(cell_types, list)
        assert len(cell_types) == len(set(cell_types))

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
        assert list(weights.index) == list(dot.spatial.obs_names)
        assert list(weights.columns) == dot.get_cell_types()

    def test_fit_without_ls_solution_runs(self):
        # Exercises the cold-start Yt initialization path in
        # _run_optimisation (the "if Yt is None" branch), only reached
        # when ls_solution=False leaves self.solution as None going into
        # fit() -- never exercised by any other test, which all use the
        # default ls_solution=True.
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False, device="cpu")
        assert dot.solution is None
        dot.fit(iterations=5, verbose=False)

        weights = dot.get_weights()
        assert weights.shape == (spatial_adata.n_obs, len(dot.get_cell_types()))
        assert np.isfinite(weights.values).all()

    def test_fit_rescues_near_zero_ls_solution_column(self):
        # Exercises the near-zero-column rescue in the warm-start branch
        # (Yt_cand[:, small] = 1.0 / C), for a spot whose LS-solution
        # column sums to < 1e-3. Hand-crafted directly on dot.solution
        # rather than relying on the real LS solve to happen to produce
        # one, for a deterministic trigger.
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False, device="cpu")
        C, S = dot.ref.n_obs, dot.spatial.n_obs
        solution = np.full((C, S), 0.5, dtype=np.float32)
        solution[:, 0] = 1e-6  # column sums to ~C*1e-6, well under 1e-3
        dot.solution = solution
        dot.fit(iterations=5, verbose=False)
        assert np.isfinite(dot.get_weights().values).all()

    def test_fit_rescales_ls_solution_with_low_sparsity_coef(self):
        # Exercises the sparsity_coef <= 0.5 rescaling branch (max_size/
        # min_size-based, vs. the >0.5 branch's simple normalize-to-1),
        # only reached with lowres mode's default sparsity_coef (0.4).
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, mode="lowres", ls_solution=False, device="cpu")
        C, S = dot.ref.n_obs, dot.spatial.n_obs
        solution = np.full((C, S), 0.5, dtype=np.float32)
        solution[:, 0] = 100.0  # column sum far exceeds max_size=20
        dot.solution = solution
        dot.fit(iterations=5, verbose=False)
        assert np.isfinite(dot.get_weights().values).all()

    def test_fit_mixes_uniform_weight_into_exact_zero_entries(self):
        # Exercises the (Yt_cand == 0).any() fallback -- a literal zero
        # surviving clamp+rescale gets blended toward uniform, avoiding a
        # degenerate all-zero entry feeding into the optimisation.
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False, device="cpu")
        C, S = dot.ref.n_obs, dot.spatial.n_obs
        solution = np.full((C, S), 0.5, dtype=np.float32)
        solution[0, 0] = 0.0  # exact zero, in a column that isn't "small" overall
        dot.solution = solution
        dot.fit(iterations=5, verbose=False)
        assert np.isfinite(dot.get_weights().values).all()

    def test_fit_rejects_old_removed_params(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        with pytest.raises(TypeError):
            dot.fit(mode="highres")

    def test_lambda_override_actually_affects_fit(self):
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_default = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_default.fit(iterations=5, verbose=False)

        dot_override = DOT(spatial=spatial_adata, ref=ref_adata, lambdas={"l_g": 0.0}, device="cpu")
        dot_override.fit(iterations=5, verbose=False)

        assert not np.allclose(dot_default.get_weights().values, dot_override.get_weights().values)

    def test_ratios_weight_actually_affects_fit(self):
        # ratios_weight/l_a defaults to 0.0 in both mode presets and was
        # never previously set to a nonzero value in any test, so the
        # abundance-matching term had never actually been exercised.
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_default = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_default.fit(iterations=5, verbose=False)

        dot_ratios = DOT(spatial=spatial_adata, ref=ref_adata, ratios_weight=1.0, device="cpu")
        dot_ratios.fit(iterations=5, verbose=False)

        assert not np.allclose(dot_default.get_weights().values, dot_ratios.get_weights().values)

    def test_cluster_weight_actually_affects_fit(self):
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_default = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_default.fit(iterations=5, verbose=False)

        dot_cw = DOT(spatial=spatial_adata, ref=ref_adata, cluster_weight=10.0, device="cpu")
        dot_cw.fit(iterations=5, verbose=False)

        assert not np.allclose(dot_default.get_weights().values, dot_cw.get_weights().values)

    def test_get_weights_at_finer_level_has_more_columns(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        coarsest_key, finest_key = ref_adata.uns["level_keys"]
        coarse_weights = dot.get_weights(level=coarsest_key)
        fine_weights = dot.get_weights(level=finest_key)

        assert list(coarse_weights.columns) == dot.get_cell_types(level=coarsest_key)
        assert list(fine_weights.columns) == dot.get_cell_types(level=finest_key)
        assert fine_weights.shape[1] >= coarse_weights.shape[1]

    def test_finer_level_weights_sum_to_coarser_level_weights(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        coarsest_key, finest_key = ref_adata.uns["level_keys"]
        coarse_weights = dot.get_weights(level=coarsest_key, normalize=False)
        fine_weights = dot.get_weights(level=finest_key, normalize=False)
        parent_of = ref_adata.obs.set_index(finest_key)[coarsest_key]

        for ct in coarse_weights.columns:
            children = [c for c in fine_weights.columns if parent_of[c] == ct]
            summed = fine_weights[children].sum(axis=1)
            assert np.allclose(summed, coarse_weights[ct])

    def test_get_weights_default_normalizes_rows_to_one(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        weights = dot.get_weights()
        row_sums = weights.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-3)

    def test_get_weights_normalize_false_returns_raw_weights(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        raw = dot.get_weights(normalize=False)
        assert np.allclose(raw.values, dot.weights)

    def test_get_weights_handles_all_zero_row_without_nan(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        dot.weights[0, :] = 0.0  # force one spot to have zero total weight
        weights = dot.get_weights(normalize=True)
        assert not np.isnan(weights.values).any()
        assert np.allclose(weights.iloc[0].values, 0.0)

    def test_get_weights_invalid_level_raises(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)
        with pytest.raises(ValueError, match="level must be one of"):
            dot.get_weights(level="bogus")

    def test_get_weights_explicit_coarsest_level_matches_default(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        coarsest_key = ref_adata.uns["level_keys"][0]
        w_default = dot.get_weights()
        w_explicit = dot.get_weights(level=coarsest_key)
        assert list(w_default.columns) == list(w_explicit.columns)
        assert np.allclose(w_default.values, w_explicit.values)

    def test_get_weights_does_not_mutate_self_weights_or_solution(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=5, verbose=False)

        weights_before = dot.weights.copy()
        solution_before = dot.solution.copy()
        finest_key = ref_adata.uns["level_keys"][1]

        dot.get_weights(normalize=True)
        dot.get_weights(normalize=False)
        dot.get_weights(level=finest_key, normalize=True)

        assert np.allclose(dot.weights, weights_before)
        assert np.allclose(dot.solution, solution_before)

    def test_dict_input_dot_only_supports_major_level(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        spatial_dict = _spatial_dict_from_adata(spatial_adata)

        with pytest.warns(FutureWarning, match="deprecated"):
            dot = DOT(spatial=spatial_dict, ref=ref_dict, device="cpu")
        dot.fit(iterations=5, verbose=False)

        assert dot.get_cell_types() == dot.get_cell_types(level="major")
        w_default = dot.get_weights()
        w_major = dot.get_weights(level="major")
        assert list(w_default.columns) == list(w_major.columns)
        assert np.allclose(w_default.values, w_major.values)

        with pytest.raises(ValueError, match="level must be one of"):
            dot.get_weights(level="subtype")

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

    def test_fit_with_cluster_weight_runs(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, cluster_weight=1.0, device="cpu")
        dot.fit(iterations=5, verbose=False)
        weights = dot.get_weights()
        assert weights.shape[0] == spatial_adata.n_obs
        assert np.isfinite(weights.values).all()

    def test_fit_with_ratios_weight_runs(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ratios_weight=1.0, device="cpu")
        dot.fit(iterations=5, verbose=False)
        weights = dot.get_weights()
        assert weights.shape[0] == spatial_adata.n_obs
        assert np.isfinite(weights.values).all()

    def test_dict_and_anndata_inputs_produce_matching_weights(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        ref_dict = _ref_dict_from_adata(ref_adata)
        spatial_dict = _spatial_dict_from_adata(spatial_adata)

        dot_adata = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_adata.fit(iterations=5, verbose=False)

        with pytest.warns(FutureWarning, match="deprecated"):
            dot_dict = DOT(spatial=spatial_dict, ref=ref_dict, device="cpu")
        dot_dict.fit(iterations=5, verbose=False)

        w_adata = dot_adata.get_weights()
        w_dict = dot_dict.get_weights()
        assert list(w_adata.columns) == list(w_dict.columns)
        assert np.allclose(w_adata.values, w_dict.values)


class TestCheckpointing:
    def test_save_and_load_checkpoint_round_trips(self, tmp_path):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, ls_solution=False, device="cpu")
        C, S = dot.ref.n_obs, dot.spatial.n_obs

        Yt = torch.rand(C, S)
        Y_best = torch.rand(C, S)
        history = {"iteration": [1, 2], "objective": [10.0, 9.0]}

        dot._save_checkpoint(
            str(tmp_path), iteration=2, Yt=Yt, Y_best=Y_best,
            f_best=9.0, lb=8.5, history=history, verbose=False,
        )
        ckpt_path = tmp_path / "checkpoint_iter_2.pkl"
        assert ckpt_path.exists()

        next_iter = dot._load_checkpoint(str(ckpt_path), verbose=False)
        assert next_iter == 3
        assert np.allclose(dot.solution, Y_best.numpy())
        assert dot.history == history

    def test_fit_saves_checkpoint_files_at_expected_frequency(self, tmp_path):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot.fit(iterations=6, verbose=False, checkpoint_dir=str(tmp_path), checkpoint_freq=2)

        saved = sorted(p.name for p in tmp_path.glob("checkpoint_iter_*.pkl"))
        assert saved == ["checkpoint_iter_2.pkl", "checkpoint_iter_4.pkl", "checkpoint_iter_6.pkl"]

    def test_resume_continues_from_checkpoint_with_comparable_quality(self, tmp_path):
        # Resuming restarts from Y_best (not the live Yt at the point of
        # interruption) and re-derives Yt through the same warm-start
        # rescaling logic used for a fresh ls_solution -- so a resumed run
        # is not bit-identical to an uninterrupted one (confirmed
        # empirically: weights can differ by ~0.09 in absolute terms even
        # though both reach comparable objective quality). Assert on
        # objective closeness, not weight equality.
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_full = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_full.fit(iterations=10, verbose=False)

        dot_part = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_part.fit(iterations=5, verbose=False, checkpoint_dir=str(tmp_path), checkpoint_freq=5)
        dot_part.fit(iterations=10, verbose=False, resume_from=str(tmp_path / "checkpoint_iter_5.pkl"))

        obj_full = dot_full.history["objective"][-1]
        obj_part = dot_part.history["objective"][-1]
        assert obj_part == pytest.approx(obj_full, rel=0.01)

        # history is scoped to the call that produced it, not cumulative
        # across the resume boundary -- a real, non-obvious behavior
        # worth pinning down rather than assuming continuity.
        assert dot_part.history["iteration"] == [6, 7, 8, 9, 10]

        assert np.isfinite(dot_part.get_weights().values).all()


def _cluster_wise_mismatch(dot):
    """
    Mean cosine distance between each reference sub-cluster's
    spatially-implied profile and its own reference profile, computed
    independently of DOT's internals -- what l_c/cluster_weight is
    supposed to reduce.
    """
    Yt = dot.solution
    X_sp = dot.spatial.X
    X_sp = X_sp.toarray() if issparse(X_sp) else np.asarray(X_sp)
    X_ref = dot.ref.X
    X_ref = X_ref.toarray() if issparse(X_ref) else np.asarray(X_ref)

    agg = Yt @ X_sp
    agg_norms = np.linalg.norm(agg, axis=1, keepdims=True)
    agg_norms[agg_norms == 0] = 1
    agg_n = agg / agg_norms

    ref_norms = np.linalg.norm(X_ref, axis=1, keepdims=True)
    ref_norms[ref_norms == 0] = 1
    ref_n = X_ref / ref_norms

    cos_sim = (agg_n * ref_n).sum(axis=1)
    return float((1 - cos_sim).mean())


class TestClusterWiseCosine:
    def test_higher_cluster_weight_reduces_cluster_profile_mismatch(self):
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_default = DOT(spatial=spatial_adata, ref=ref_adata, device="cpu")
        dot_default.fit(iterations=30, verbose=False)

        dot_cw = DOT(spatial=spatial_adata, ref=ref_adata, cluster_weight=10.0, device="cpu")
        dot_cw.fit(iterations=30, verbose=False)

        assert _cluster_wise_mismatch(dot_cw) < _cluster_wise_mismatch(dot_default)

    def test_batched_and_unbatched_cluster_weight_agree(self):
        ref_adata, spatial_adata = _make_dot_inputs()

        dot_single_batch = DOT(
            spatial=spatial_adata, ref=ref_adata, cluster_weight=5.0, batch_size=1000, device="cpu",
        )
        dot_single_batch.fit(iterations=15, verbose=False)

        dot_many_batches = DOT(
            spatial=spatial_adata, ref=ref_adata, cluster_weight=5.0, batch_size=1, device="cpu",
        )
        dot_many_batches.fit(iterations=15, verbose=False)

        assert np.allclose(
            dot_single_batch.get_weights().values, dot_many_batches.get_weights().values, atol=1e-5,
        )

    def test_fit_with_cluster_weight_and_mixed_precision_runs(self):
        ref_adata, spatial_adata = _make_dot_inputs()
        dot = DOT(spatial=spatial_adata, ref=ref_adata, cluster_weight=1.0, device="cpu")
        dot.fit(iterations=5, verbose=False, use_mixed_precision=True)
        weights = dot.get_weights()
        assert np.isfinite(weights.values).all()

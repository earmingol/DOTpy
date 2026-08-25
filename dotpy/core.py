import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import warnings
from typing import Optional, Dict, Union, Callable
from anndata import AnnData
from scipy.sparse import issparse, triu
from scipy import linalg as sp_linalg
import time
import pickle
from pathlib import Path

from ._exceptions import find_stack_level
from .preprocessing import _symmetric_pairs_matrix


def _ref_to_anndata(ref: Union[Dict, AnnData]) -> AnnData:
    """Accept the legacy dict shape or a real AnnData; normalize to AnnData."""
    if isinstance(ref, AnnData):
        return ref
    if not isinstance(ref, dict):
        raise TypeError(f"ref must be a dict or AnnData, got {type(ref).__name__}")

    warnings.warn(
        "Passing a dict for ref is deprecated, pass the AnnData returned by "
        "setup_reference() instead.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    clusters = ref['clusters']
    major = np.empty(ref['X_sparse'].shape[0], dtype=object)
    for ct, idx in clusters.items():
        major[np.asarray(idx)] = ct
    obs = pd.DataFrame({'major': major})
    obs.index = obs.index.astype(str)
    var = pd.DataFrame(index=np.asarray(ref['genes']))
    adata = AnnData(X=ref['X_sparse'], obs=obs, var=var)
    adata.uns['ratios'] = ref['ratios']
    adata.uns['level_keys'] = ['major']
    return adata


def _spatial_to_anndata(spatial: Union[Dict, AnnData]) -> AnnData:
    """Accept the legacy dict shape or a real AnnData; normalize to AnnData."""
    if isinstance(spatial, AnnData):
        return spatial
    if not isinstance(spatial, dict):
        raise TypeError(f"spatial must be a dict or AnnData, got {type(spatial).__name__}")

    warnings.warn(
        "Passing a dict for spatial is deprecated, pass the AnnData returned "
        "by setup_spatial() instead.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    n_spots = spatial['X_sparse'].shape[0]
    obs = pd.DataFrame(index=[str(i) for i in range(n_spots)])
    var = pd.DataFrame(index=np.asarray(spatial['genes']))
    adata = AnnData(X=spatial['X_sparse'], obs=obs, var=var)
    adata.obsm['spatial'] = np.asarray(spatial['coords'])

    pairs = spatial.get('pairs')
    if pairs is not None:
        adata.obsp['dot_spatial_pairs'] = _symmetric_pairs_matrix(
            np.asarray(pairs['i']), np.asarray(pairs['j']), np.asarray(pairs['w']), n=n_spots
        )
    return adata


def _clusters_at_level(ref: AnnData, level: Optional[str] = None) -> Dict[str, np.ndarray]:
    """
    Cell type at the given hierarchy level -> positional row indices in ref.
    Defaults to the coarsest level; raises if level isn't a valid one.
    """
    level_keys = ref.uns['level_keys']
    if level is None:
        level = level_keys[0]
    elif level not in level_keys:
        raise ValueError(f"level must be one of {list(level_keys)}, got {level!r}")

    labels = ref.obs[level].values
    return {ct: np.where(labels == ct)[0] for ct in pd.unique(labels)}


# Mode is a convenience preset: it only supplies *defaults* for the
# weights below, individually-passed values always win over it. spot_weight
# is deliberately absent here -- its default depends on the resolved
# max_size (see __init__), not on mode directly.
MODE_PRESETS: Dict[str, Dict[str, float]] = {
    'highres': dict(gene_weight=1.0, spatial_weight=0.01, ratios_weight=0.0, sparsity_coef=0.6, cluster_weight=0.0, max_size=1),
    'lowres':  dict(gene_weight=1.0, spatial_weight=0.01, ratios_weight=0.0, sparsity_coef=0.4, cluster_weight=0.0, max_size=20),
}

_LAMBDA_KEYS = {'l_a', 'l_g', 'l_i', 'l_sp', 'l_s', 'l_c'}


def _validate_weights(
    gene_weight: float,
    spot_weight: float,
    spatial_weight: float,
    ratios_weight: float,
    sparsity_coef: float,
    cluster_weight: float,
) -> None:
    """
    Validate the optimisation loss weights, matching the original R/paper
    formulas (see _default_weights_to_lambdas).
    """
    raw = {
        'gene_weight': gene_weight,
        'spot_weight': spot_weight,
        'spatial_weight': spatial_weight,
        'ratios_weight': ratios_weight,
        'cluster_weight': cluster_weight
    }
    for name, value in raw.items():
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    if sum(raw.values()) <= 0:
        raise ValueError(
            "At least one of gene_weight, spot_weight, spatial_weight, "
            "ratios_weight must be > 0."
        )
    if not (0 <= sparsity_coef <= 1):
        raise ValueError(f"sparsity_coef must be in [0, 1], got {sparsity_coef}")


def _default_weights_to_lambdas(
    weights: Dict[str, float],
    *,
    S: int,
    G: int,
    C: int,
    max_size: int,
    n_pairs: int,
    has_pairs: bool,
) -> Dict[str, float]:
    """
    The original R/paper formulas for turning loss weights into the actual
    optimisation coefficients (lambdas). l_i already folds in
    (1 - sparsity_coef) here, once, rather than re-applying it inside the
    optimisation loop -- this is what makes a direct lambdas={'l_i': ...}
    override in DOT.__init__() actually stick, instead of being silently
    scaled down further by sparsity_coef at the point of use.
    """
    sparsity_coef = weights['sparsity_coef']
    return {
        'l_a': weights['ratios_weight'] / max_size,
        'l_g': weights['gene_weight'] * S / G,
        'l_i': weights['spot_weight'] * (1 - sparsity_coef),
        'l_sp': weights['spot_weight'] * sparsity_coef / max_size,
        'l_c': weights['cluster_weight'] * S / C,
        'l_s': weights['spatial_weight'] * S / (max_size * n_pairs) if has_pairs else 0.0,
    }


def _resolve_lambdas(
    weights: Dict[str, float],
    lambdas: Optional[Dict[str, float]],
    weights_to_lambdas: Callable,
    *,
    S: int,
    G: int,
    C: int,
    max_size: int,
    n_pairs: int,
    has_pairs: bool,
) -> Dict[str, float]:
    """
    Resolve the final optimisation coefficients: weights_to_lambdas's
    output, with any direct lambdas overrides applied on top. l_s is
    forced to 0 (with a warning) if it would otherwise be nonzero despite
    no spatial pairs existing, so opt_config['lambdas'] stays truthful
    regardless of whether that came from the weight-derived default or an
    explicit override.
    """
    lambdas = lambdas or {}
    unknown = set(lambdas) - _LAMBDA_KEYS
    if unknown:
        raise ValueError(
            f"lambdas contains unknown keys {sorted(unknown)}, "
            f"must be a subset of {sorted(_LAMBDA_KEYS)}"
        )

    computed_lambdas = weights_to_lambdas(
        weights, S=S, G=G, C=C, max_size=max_size, n_pairs=n_pairs, has_pairs=has_pairs,
    )
    missing = _LAMBDA_KEYS - set(computed_lambdas)
    if missing:
        raise ValueError(
            f"weights_to_lambdas must return all of {sorted(_LAMBDA_KEYS)}, "
            f"missing {sorted(missing)}"
        )

    final_lambdas = {**computed_lambdas, **lambdas}
    if not has_pairs and final_lambdas['l_s'] != 0:
        warnings.warn(
            "l_s (spatial coherence) is nonzero, but no spatial neighbour "
            "pairs were found in spatial -- it will have no effect on "
            "fitting.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        final_lambdas['l_s'] = 0.0

    return final_lambdas


class DOT:
    """Deconvolution by Optimal Transport – GPU-optimised batched solver."""

    def __init__(
        self,
        spatial: Union[Dict, AnnData],
        ref: Union[Dict, AnnData],
        mode: str = 'highres',
        gene_weight: Optional[float] = None,
        spot_weight: Optional[float] = None,
        spatial_weight: Optional[float] = None,
        ratios_weight: Optional[float] = None,
        sparsity_coef: Optional[float] = None,
        cluster_weight: Optional[float] = None,
        max_size: Optional[int] = None,
        min_size: int = 1,
        lambdas: Optional[Dict[str, float]] = None,
        weights_to_lambdas: Callable = _default_weights_to_lambdas,
        ls_solution: bool = True,
        batch_size: int = 500,
        device: Optional[str] = None,
        verbose: bool = False,
    ):
        """
        Parameters
        ----------
        spatial, ref : Dict or AnnData
            Output AnnData of setup_spatial() / setup_reference(). Dict is the
            legacy shape and still supported, but deprecated.
        mode : ``'highres'`` or ``'lowres'``
            Convenience preset supplying defaults for gene_weight,
            spatial_weight, ratios_weight, sparsity_coef, and max_size. Any
            of those passed explicitly overrides the preset's value for it.
        gene_weight, spatial_weight, ratios_weight : float, optional
            Relative weight of, respectively: gene-wise cosine fit, spatial
            coherence, and reference abundance matching, matching the original 
            weight-to-lambda formulas (see weights_to_lambdas).
        spot_weight : float, optional
            Relative weight of spot-wise cosine fit. Defaults to 1.0 if the
            resolved max_size == 1, else 0.25 (matches the original R/paper
            behaviour) -- this default depends on max_size, not mode alone.
        sparsity_coef : float, optional
            In [0, 1]. Mixing ratio, within spot_weight's own share, between
            spot-wise cosine fit (1 - sparsity_coef) and sparsity
            (sparsity_coef).
        cluster_weight : float, optional
            Relative weight of cluster-wise cosine fit (does each reference
            sub-cluster's spatially-implied expression profile still
            resemble its own reference profile). Defaults to 0 (off),
            matching the original R default. Not yet consumed by
            fit() -- computed and shown in print_config(), but has no
            effect on the optimisation until a later step lands.
        max_size, min_size : int
            Frank-Wolfe box constraint: min/max "cells" a spot's mass can
            represent.
        lambdas : dict, optional
            Direct overrides for the actual optimisation coefficients
            (any subset of 'l_a', 'l_g', 'l_i', 'l_sp', 'l_s', 'l_c'), applied
            after weights_to_lambdas, bypassing weight-based scaling
            entirely for just those terms. Everything not present here
            still comes from the weights above.
        weights_to_lambdas : callable, optional
            Computes the coefficients from the resolved weights. Defaults
            to the original R/paper formulas. Signature:
            (weights: dict, *, S, G, C, max_size, n_pairs, has_pairs) -> dict,
            returning all of 'l_a', 'l_g', 'l_i', 'l_sp', 'l_s', 'l_c'.
        ls_solution : bool
            Use ridge-regularised least-squares initialisation (recommended).
        batch_size : int
            Batch size for GPU processing.
        device : str, optional
            'cuda' or 'cpu'.
        verbose : bool
            Print the resolved optimisation config (see print_config()).
        """
        ref = _ref_to_anndata(ref)
        spatial = _spatial_to_anndata(spatial)

        # --- Gene alignment ---
        spatial_genes = np.asarray(spatial.var_names)
        ref_genes = np.asarray(ref.var_names)
        common_genes = np.intersect1d(spatial_genes, ref_genes)
        if len(common_genes) == 0:
            raise ValueError("No common genes found between spatial and reference data")
        else:
            print(f"{len(common_genes)} genes overlap between reference and spatial data")

        # Index both matrices in the same explicit order so columns correspond.
        sp_lookup = {gene: i for i, gene in enumerate(spatial_genes)}
        rf_lookup = {gene: i for i, gene in enumerate(ref_genes)}
        sp_idx = np.fromiter((sp_lookup[g] for g in common_genes), dtype=np.int64)
        rf_idx = np.fromiter((rf_lookup[g] for g in common_genes), dtype=np.int64)

        self.spatial = spatial[:, sp_idx].copy()
        self.ref = ref[:, rf_idx].copy()
        self.device = device or 'cpu'

        # --- Optimisation config ---
        if mode not in MODE_PRESETS:
            raise ValueError(f"mode must be one of {list(MODE_PRESETS)}, got {mode!r}")
        preset = MODE_PRESETS[mode]

        max_size = preset['max_size'] if max_size is None else max_size
        gene_weight = preset['gene_weight'] if gene_weight is None else gene_weight
        spot_weight = (1.0 if max_size == 1 else 0.25) if spot_weight is None else spot_weight
        spatial_weight = preset['spatial_weight'] if spatial_weight is None else spatial_weight
        ratios_weight = preset['ratios_weight'] if ratios_weight is None else ratios_weight
        sparsity_coef = preset['sparsity_coef'] if sparsity_coef is None else sparsity_coef
        cluster_weight = preset['cluster_weight'] if cluster_weight is None else cluster_weight

        _validate_weights(
            gene_weight, spot_weight, spatial_weight, ratios_weight, sparsity_coef, cluster_weight,
        )

        weights = {
            'gene_weight': gene_weight,
            'spot_weight': spot_weight,
            'spatial_weight': spatial_weight,
            'ratios_weight': ratios_weight,
            'sparsity_coef': sparsity_coef,
            'cluster_weight': cluster_weight,
        }

        self._weights_to_lambdas = weights_to_lambdas

        S = self.spatial.n_obs
        G = self.spatial.n_vars
        C = self.ref.n_obs
        has_pairs = 'dot_spatial_pairs' in self.spatial.obsp
        n_pairs = triu(self.spatial.obsp['dot_spatial_pairs'], k=1).nnz if has_pairs else 0

        self.opt_config = {
            'mode': mode,
            'weights': weights,
            'lambdas': _resolve_lambdas(
                weights, lambdas, weights_to_lambdas,
                S=S, G=G, C=C, max_size=max_size, n_pairs=n_pairs, has_pairs=has_pairs,
            ),
            'lambda_overrides': set(lambdas) if lambdas else set(),
            'max_size': max_size,
            'min_size': min_size,
            'has_pairs': has_pairs,
            'n_pairs': n_pairs,
        }

        self.batch_size = batch_size
        self.solution = None
        self.weights = None
        self.history = None

        if ls_solution:
            self.solution = self._ls_solution()

        if verbose:
            self.print_config()

    # ------------------------------------------------------------------
    # Config inspection
    # ------------------------------------------------------------------
    def print_config(self) -> None:
        """Print the resolved optimisation configuration."""
        cfg = self.opt_config
        w = cfg['weights']
        final_lambdas = cfg['lambdas']
        overrides = cfg['lambda_overrides']
        has_pairs = cfg['has_pairs']
        is_default = self._weights_to_lambdas is _default_weights_to_lambdas

        print(f"DOT optimisation configuration (mode={cfg['mode']!r}):")
        print()
        print("weights:")
        for name in ('gene_weight', 'spot_weight', 'sparsity_coef', 'cluster_weight', 'spatial_weight', 'ratios_weight'):
            print(f"  {name:<15}: {w[name]:.4f}")
        print(f"  max_size/min_size: {cfg['max_size']}/{cfg['min_size']}")
        if not is_default:
            print(
                f"  (weights_to_lambdas: custom function {self._weights_to_lambdas.__name__!r} -- "
                "weight/lambda mapping below is not the default formula)"
            )
        print()

        # Recompute the weight/transform-derived (pre-override) lambdas
        # fresh, purely for this display -- cheap (five floats), and avoids
        # threading a second return value through _resolve_lambdas' already
        # tested contract.
        S = self.spatial.n_obs
        G = self.spatial.n_vars
        C = self.ref.n_obs
        weight_derived = self._weights_to_lambdas(
            w, S=S, G=G, C=C, max_size=cfg['max_size'], n_pairs=cfg['n_pairs'], has_pairs=has_pairs,
        )

        formulas = {
            'l_a': 'ratios_weight',
            'l_g': 'gene_weight',
            'l_i': 'spot_weight * (1 - sparsity_coef)',
            'l_sp': 'spot_weight * sparsity_coef',
            'l_c': 'cluster_weight',
            'l_s': 'spatial_weight',
        }

        rows = []
        for key in ('l_g', 'l_i', 'l_sp', 'l_c', 'l_s', 'l_a'):
            notes = []
            if key in overrides:
                notes.append(f"user-set directly (weights alone: {weight_derived[key]:.4f})")
            if key == 'l_s' and not has_pairs:
                notes.append("inactive (no spatial pairs)")
            row = {'term': key, 'lambda': final_lambdas[key], 'notes': ", ".join(notes)}
            if is_default:
                row['weight param'] = formulas[key]
            rows.append(row)

        columns = ['term', 'weight param', 'lambda', 'notes'] if is_default \
            else ['term', 'lambda', 'notes']
        df = pd.DataFrame(rows, columns=columns).set_index('term')
        print(df.to_string(float_format=lambda x: f"{x:.4f}"))

    # ------------------------------------------------------------------
    # Least-squares initialisation
    # ------------------------------------------------------------------
    def _ls_solution(self, lambda_ridge: float = 100.0) -> np.ndarray:
        """Ridge-regularised LS init.  Exploits sparsity when possible."""
        X_ref = self.ref.X
        X_sp = self.spatial.X

        if issparse(X_ref):
            X_ref_d = X_ref.toarray().astype(np.float32)
        else:
            X_ref_d = np.asarray(X_ref, dtype=np.float32)

        if issparse(X_sp):
            X_sp_d = X_sp.toarray().astype(np.float32)
        else:
            X_sp_d = np.asarray(X_sp, dtype=np.float32)

        C = X_ref_d.shape[0]

        # (Xref Xref^T + λI) is small (C×C), solve directly
        XtX = X_ref_d @ X_ref_d.T
        XtX[np.diag_indices(C)] += lambda_ridge

        XtY = X_ref_d @ X_sp_d.T  # C × S

        # Use scipy's optimised symmetric positive-definite solver
        solution = sp_linalg.solve(XtX, XtY, assume_a='pos', overwrite_a=True)
        np.maximum(solution, 0, out=solution)
        return solution

    # ------------------------------------------------------------------
    # Public fit
    # ------------------------------------------------------------------
    def fit(
        self,
        iterations: int = 100,
        gap_threshold: float = 0.01,
        verbose: bool = False,
        checkpoint_dir: Optional[str] = None,
        checkpoint_freq: int = 10,
        resume_from: Optional[str] = None,
        use_mixed_precision: bool = False,
    ) -> 'DOT':
        """
        Run DOT optimisation.

        The optimisation objective itself (mode / weights / sparsity_coef /
        max_size / lambdas) is configured at DOT() construction time.

        Parameters
        ----------
        iterations : int
            Frank-Wolfe iterations.
        gap_threshold : float
            Relative duality gap for convergence.
        verbose : bool
        checkpoint_dir / checkpoint_freq : checkpointing.
        resume_from : str, optional
            Path to a previous checkpoint.
        use_mixed_precision : bool
            Use float16 intermediates on GPU (saves memory).
        """
        start_iter = 1
        if resume_from is not None:
            start_iter = self._load_checkpoint(resume_from, verbose)

        self._run_optimisation(
            iterations=iterations,
            gap_threshold=gap_threshold,
            verbose=verbose,
            checkpoint_dir=checkpoint_dir,
            checkpoint_freq=checkpoint_freq,
            start_iteration=start_iter,
            use_mixed_precision=use_mixed_precision,
        )
        return self

    # ------------------------------------------------------------------
    # Core optimisation loop
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run_optimisation(
        self,
        iterations, gap_threshold, verbose,
        checkpoint_dir, checkpoint_freq, start_iteration,
        use_mixed_precision=False,
    ):
        device_str = self.device
        use_gpu = device_str == 'cuda' and torch.cuda.is_available()
        device = torch.device(device_str if use_gpu else 'cpu')

        # Compute dtype – optionally float16 for intermediates
        compute_dtype = torch.float32
        if use_mixed_precision and use_gpu:
            compute_dtype = torch.float16

        # ============================================================
        # 1. Prepare data on CPU
        # ============================================================
        X_ref_np = self.ref.X.toarray().astype(np.float32) \
            if issparse(self.ref.X) else np.asarray(self.ref.X, dtype=np.float32)
        X_sp_np = self.spatial.X.toarray().astype(np.float32) \
            if issparse(self.spatial.X) else np.asarray(self.spatial.X, dtype=np.float32)

        S, G = X_sp_np.shape
        C = X_ref_np.shape[0]

        clusters = _clusters_at_level(self.ref)
        cell_types = list(clusters.keys())
        K = len(cell_types)

        # Cluster → major type mapping (vectorised)
        cluster_to_major = np.zeros(C, dtype=np.int64)
        cluster_indices_list = []            # list of np arrays per major type
        for k, ct in enumerate(cell_types):
            idx = np.asarray(clusters[ct])
            cluster_to_major[idx] = k
            cluster_indices_list.append(idx)

        sc_ratios = np.array([self.ref.uns['ratios'][ct] for ct in cell_types], dtype=np.float32)
        sc_ratios /= sc_ratios.sum()

        max_size = self.opt_config['max_size']
        min_size = self.opt_config['min_size']
        # Only needed below for warm-start rescaling -- the loop itself
        # reads l_i/l_sp, which already fold sparsity_coef in (see
        # _default_weights_to_lambdas).
        sparsity_coef = self.opt_config['weights']['sparsity_coef']

        r_st = np.full(S, 0.9 * min_size + 0.1 * max_size, dtype=np.float32)
        n_st = r_st.sum()
        r_sc = sc_ratios * n_st
        r_sc_ex = r_sc[cluster_to_major]

        # Loss coefficients, resolved once at DOT() construction time.
        lambdas = self.opt_config['lambdas']
        l_a = lambdas['l_a']
        l_g = lambdas['l_g']
        l_i = lambdas['l_i']
        l_sp = lambdas['l_sp']
        l_c = lambdas['l_c']
        l_s = lambdas['l_s']

        use_pairs = self.opt_config['has_pairs'] and l_s > 0
        if use_pairs:
            pairs_mat = triu(self.spatial.obsp['dot_spatial_pairs'], k=1).tocoo()
            pairs_i_np = pairs_mat.row.astype(np.int64)
            pairs_j_np = pairs_mat.col.astype(np.int64)
            pairs_w_np = pairs_mat.data.astype(np.float32)

        if l_c > 0:
            w_sc = np.zeros(C, dtype=np.float32)
            for k in range(K):
                idx = cluster_indices_list[k]
                w_sc[idx] = r_sc[k] / len(idx)
            w_sc = w_sc / w_sc.sum() * C

        # ============================================================
        # 2. Move to device ONCE
        # ============================================================
        X_ref = torch.from_numpy(X_ref_np).to(device)      # C × G
        X_sp = torch.from_numpy(X_sp_np).to(device)         # S × G
        X_ref_norm = F.normalize(X_ref, p=2, dim=1)         # C × G  (L2-normed rows)
        X_sp_row_norm = F.normalize(X_sp, p=2, dim=1)       # S × G  (spot-wise cosine + linear sparsity)
        X_sp_col_norm = F.normalize(X_sp, p=2, dim=0)       # S × G  (gene-wise cosine)
        if l_c > 0:
            X_sp_norms = X_sp.norm(dim=1, keepdim=True)     # S × 1  (raw magnitude, cluster-wise cosine)
        del X_sp                                              # free – reconstructed per-batch below if needed

        c2m = torch.from_numpy(cluster_to_major).to(device)
        r_sc_t = torch.from_numpy(r_sc).to(device)
        sc_ratios_t = torch.from_numpy(sc_ratios).to(device)
        r_st_t = torch.from_numpy(r_st).to(device)
        if l_c > 0:
            w_sc_t = torch.from_numpy(w_sc).to(device)

        # Pre-build scatter indices for cluster→major aggregation
        # cluster_scatter[c] = k  (same as c2m, but we keep both for clarity)
        # For fast scatter_add we need indices repeated for all S columns –
        # but that's too large; instead we'll use a loop over K major types
        # with pre-built index tensors (each is small).
        major_idx_tensors = []
        for k in range(K):
            major_idx_tensors.append(
                torch.from_numpy(cluster_indices_list[k]).to(device)
            )

        if use_pairs:
            p_i = torch.from_numpy(pairs_i_np).to(device)
            p_j = torch.from_numpy(pairs_j_np).to(device)
            p_w = torch.from_numpy(pairs_w_np).to(device) * 0.5 / np.log(2)

        del X_ref_np, X_sp_np  # free CPU copies

        # ============================================================
        # 3. Initialise solution Yt  (C × S) on device
        # ============================================================
        Yt = None
        if self.solution is not None:
            Yt_cand = torch.from_numpy(self.solution.astype(np.float32)).to(device)
            if Yt_cand.shape == (C, S):
                Yt_cand.clamp_(min=0)
                cs = Yt_cand.sum(dim=0)
                small = cs < 1e-3
                if small.any():
                    Yt_cand[:, small] = 1.0 / C

                cs_factors = torch.ones(S, device=device)
                if sparsity_coef > 0.5:
                    cs_factors[~small] = 1.0 / cs[~small]
                else:
                    cs_high = cs > max_size
                    cs_factors[cs_high] = max_size / cs[cs_high]
                    cs_low = (cs < min_size) & ~small
                    cs_factors[cs_low] = min_size / cs[cs_low]

                Yt_cand.mul_(cs_factors.unsqueeze(0))
                if (Yt_cand == 0).any():
                    cs_weight = 0.99
                    Yt_cand = Yt_cand * cs_weight + (1.0 - cs_weight) / C
                Yt = Yt_cand

        if Yt is None:
            initial = torch.zeros(C, device=device)
            for k, ct in enumerate(cell_types):
                idx_t = major_idx_tensors[k]
                initial[idx_t] = sc_ratios_t[k] / len(idx_t)
            Yt = initial.unsqueeze(1) * r_st_t.unsqueeze(0)

            mix_weight = 0.1
            Yt = Yt * mix_weight

            linear_dcosine = 1 - X_ref_norm @ X_sp_row_norm.T
            c_min = linear_dcosine.argmin(dim=0)
            s_idx = torch.arange(S, device=device)
            Yt[c_min, s_idx] += (1 - mix_weight) * r_st_t

            del linear_dcosine

        # ============================================================
        # 4. Optimisation loop
        # ============================================================
        f_best = float('inf')
        lb = float('-inf')
        Y_best = None

        history = {k: [] for k in ['iteration', 'objective', 'upper_bound',
                                    'lower_bound', 'gap', 'time']}

        lg2 = np.log(2)
        batch = self.batch_size
        n_batches = int(np.ceil(S / batch))

        if verbose:
            dev_name = "GPU" if use_gpu else "CPU"
            print(f"Optimising on {dev_name} | S={S} C={C} G={G} K={K}")
            print(f"  batches={n_batches} × {batch} spots"
                  f" | mixed_prec={'ON' if compute_dtype==torch.float16 else 'OFF'}")

        for iteration in range(start_iteration, iterations + 1):
            t0 = time.time()

            # ---- Aggregate Yt → Ytk  (K × S) ----
            Ytk = torch.zeros(K, S, device=device, dtype=torch.float32)
            for k in range(K):
                idx_t = major_idx_tensors[k]
                Ytk[k] = Yt[idx_t].sum(dim=0)

            rho_tk = Ytk.sum(dim=1).clamp(min=1e-10)       # K
            rho_t_ex = rho_tk[c2m]                           # C

            Dt = torch.zeros_like(Yt)                        # C × S  (gradient)

            # ============ ABUNDANCE MATCHING ============
            ratio_err = 0.0
            if l_a > 0:
                rho_avg = (rho_tk + r_sc_t) * 0.5
                log_rho = 0.5 * _safe_log2(rho_tk / rho_avg)
                log_rsc = 0.5 * _safe_log2(r_sc_t / rho_avg)
                ratio_err = (rho_tk * log_rho + r_sc_t * log_rsc).sum().item()
                d_ratio = l_a * log_rho[c2m]                # C
                Dt.add_(d_ratio.unsqueeze(1))

            # ============ SPOT-WISE COSINE  (batched) ============
            dcosine_st = 0.0
            dcosine_lin = 0.0

            need_spot = l_i > 0 or l_sp > 0
            if need_spot:
                for b in range(n_batches):
                    s0 = b * batch
                    s1 = min(s0 + batch, S)
                    Yt_b = Yt[:, s0:s1]                       # C × b
                    Xsp_b_n = X_sp_row_norm[s0:s1]             # b × G  (L2-normed rows)

                    # predicted expression  b × G
                    if compute_dtype == torch.float16:
                        st_xt = Yt_b.T.half() @ X_ref.half()
                        st_xt = st_xt.float()
                    else:
                        st_xt = Yt_b.T @ X_ref

                    # -- spot-wise cosine --
                    if l_i > 0:
                        norms = st_xt.norm(dim=1, keepdim=True).clamp(min=1e-10)
                        st_xt_n = st_xt / norms

                        csi = (Xsp_b_n * st_xt_n).sum(dim=1)
                        di = (1 - csi).clamp(min=0)
                        d_i_grad = _sqrt_env_grad(di)
                        di_sqrt = _sqrt_env(di)
                        dcosine_st += di_sqrt.sum().item()

                        st_de = l_i * (Xsp_b_n - st_xt_n * csi.unsqueeze(1)) \
                            * d_i_grad.unsqueeze(1) / norms

                        if compute_dtype == torch.float16:
                            Dt[:, s0:s1] -= (st_de.half() @ X_ref.half().T).float().T
                        else:
                            Dt[:, s0:s1] -= (st_de @ X_ref.T).T

                    # -- linear sparsity --
                    if l_sp > 0:
                        if compute_dtype == torch.float16:
                            lin_d = (1 - X_ref_norm.half() @ Xsp_b_n.half().T).float()
                        else:
                            lin_d = 1 - X_ref_norm @ Xsp_b_n.T
                        lin_d.clamp_(min=0).sqrt_()
                        Dt[:, s0:s1].add_(lin_d, alpha=l_sp)
                        dcosine_lin += (Yt_b * lin_d).sum().item()

            # ============ CLUSTER-WISE COSINE  (batched) ============
            dcosine_sc = 0.0
            if l_c > 0:
                # pass 1: accumulate each cluster's spatially-implied
                # profile in chunks -- raw X_sp isn't kept resident, so
                # each batch's values are reconstructed from the
                # already-normalized rows and their stored magnitude
                sc_xt = torch.zeros(C, G, device=device, dtype=torch.float32)  # C × G
                for b in range(n_batches):
                    s0 = b * batch
                    s1 = min(s0 + batch, S)
                    Yt_b = Yt[:, s0:s1]                       # C × b
                    Xsp_b = X_sp_row_norm[s0:s1] * X_sp_norms[s0:s1]  # b × G  (reconstructed raw)

                    if compute_dtype == torch.float16:
                        sc_xt += (Yt_b.half() @ Xsp_b.half()).float()
                    else:
                        sc_xt += Yt_b @ Xsp_b

                sc_xt_inorms = sc_xt.norm(dim=1, keepdim=True).clamp(min=1e-10)
                sc_xt_n = sc_xt / sc_xt_inorms

                csc = (sc_xt_n * X_ref_norm).sum(dim=1)
                dc = (1 - csc).clamp(min=0)
                dc_coefs = w_sc_t / sc_xt_inorms.squeeze(1)

                dc_coefs = dc_coefs * _sqrt_env_grad(dc)
                dc_sqrt = _sqrt_env(dc)
                dcosine_sc = (dc_sqrt * w_sc_t).sum().item()

                sc_de = l_c * (X_ref_norm - sc_xt_n * csc.unsqueeze(1)) * dc_coefs.unsqueeze(1)

                # pass 2: broadcast the small per-cluster correction back
                # onto every spot, again reconstructing raw values batch
                # by batch
                for b in range(n_batches):
                    s0 = b * batch
                    s1 = min(s0 + batch, S)
                    Xsp_b = X_sp_row_norm[s0:s1] * X_sp_norms[s0:s1]  # b × G

                    if compute_dtype == torch.float16:
                        Dt[:, s0:s1] -= (Xsp_b.half() @ sc_de.half().T).float().T
                    else:
                        Dt[:, s0:s1] -= (Xsp_b @ sc_de.T).T

            # ============ GENE-WISE COSINE  (chunked) ============
            dcosine_g = 0.0
            if l_g > 0:
                # Full predicted expression  S × G  (may be large)
                # Chunk by genes to limit memory when G is huge
                GENE_CHUNK = max(256, G)  # process all at once if feasible
                st_xt_full = Yt.T @ X_ref                      # S × G

                st_gnorms = st_xt_full.norm(dim=0, keepdim=True).clamp(min=1e-10)
                st_gn = st_xt_full / st_gnorms                  # S × G

                csg = (st_gn * X_sp_col_norm).sum(dim=0)        # G
                dg = (1 - csg).clamp(min=0)
                dg_coefs = _sqrt_env_grad(dg) / st_gnorms.squeeze(0)
                dg = _sqrt_env(dg)
                dcosine_g = dg.sum().item()

                # gradient  S × G
                st_de_g = l_g * (X_sp_col_norm - st_gn * csg.unsqueeze(0)) * dg_coefs.unsqueeze(0)
                Dt -= (st_de_g @ X_ref.T).T

                del st_xt_full, st_gn, st_de_g  # free

            # ============ SPATIAL COHERENCE  (vectorised) ============
            d_s = 0.0
            if use_pairs:
                # Ytk is K × S
                # Vectorised over all pairs at once
                n_pairs = p_i.shape[0]

                # Batch pairs if very many to limit memory
                PAIR_BATCH = min(n_pairs, 200_000)
                Dtk = torch.zeros_like(Ytk)

                for pb_start in range(0, n_pairs, PAIR_BATCH):
                    pb_end = min(pb_start + PAIR_BATCH, n_pairs)
                    bi = p_i[pb_start:pb_end]
                    bj = p_j[pb_start:pb_end]
                    bw = p_w[pb_start:pb_end]              # already *= 0.5/ln2

                    Yi = Ytk[:, bi]                        # K × batch_pairs
                    Yj = Ytk[:, bj]                        # K × batch_pairs
                    Ym = 0.5 * (Yi + Yj)                   # K × batch_pairs

                    log_Yi = _safe_log2(Yi / (Ym + 1e-10))
                    log_Yj = _safe_log2(Yj / (Ym + 1e-10))

                    # Weighted JSD contributions
                    w_exp = bw.unsqueeze(0)                # 1 × batch_pairs
                    d_s += (w_exp * (Yi * log_Yi + Yj * log_Yj)).sum().item()

                    grad_i = (l_s * w_exp) * log_Yi        # K × batch_pairs
                    grad_j = (l_s * w_exp) * log_Yj

                    # Scatter-add gradients back (vectorised)
                    Dtk.scatter_add_(1, bi.unsqueeze(0).expand(K, -1), grad_i)
                    Dtk.scatter_add_(1, bj.unsqueeze(0).expand(K, -1), grad_j)

                # Map Dtk (K×S) → Dt (C×S)
                for k in range(K):
                    idx_t = major_idx_tensors[k]
                    Dt[idx_t] += Dtk[k].unsqueeze(0)

            # ============ FRANK-WOLFE STEP  (vectorised) ============
            # argmin over C for each of S columns
            kk = torch.argmin(Dt, dim=0)                    # S
            min_vals = Dt[kk, torch.arange(S, device=device)]

            # Build Yt_h  (C × S) – sparse in practice
            Yt_h = torch.zeros_like(Yt)
            fill_val = torch.where(min_vals < 0,
                                   torch.tensor(float(max_size), device=device),
                                   torch.tensor(float(min_size), device=device))
            Yt_h[kk, torch.arange(S, device=device)] = fill_val

            # ---- Objective + gap ----
            ft = (l_i * dcosine_st
                  + l_sp * dcosine_lin
                  + l_c * dcosine_sc
                  + l_g * dcosine_g
                  + l_s * d_s
                  + l_a * ratio_err)

            gap = (Dt * (Yt - Yt_h)).sum().item()

            if ft < f_best:
                f_best = ft
                Y_best = Yt.clone()

            lb = max(lb, ft - gap)
            rel_gap = gap / abs(f_best) if abs(f_best) > 1e-10 else gap

            step = min(0.99, 2.0 / (iteration + 1))
            elapsed = time.time() - t0

            if verbose and (iteration % 10 == 1 or iteration == iterations):
                extras = f", GPU mem={torch.cuda.max_memory_allocated()/1024**2:.0f}MB" \
                    if use_gpu else ""
                print(f"Iter {iteration:3d}: obj={ft:8.4f}  gap={rel_gap:6.4f}  "
                      f"t={elapsed:5.2f}s{extras}")

            history['iteration'].append(iteration)
            history['objective'].append(ft)
            history['upper_bound'].append(f_best)
            history['lower_bound'].append(lb if lb != float('-inf') else None)
            history['gap'].append(rel_gap)
            history['time'].append(elapsed)

            # Checkpoint
            if checkpoint_dir and iteration % checkpoint_freq == 0:
                self._save_checkpoint(
                    checkpoint_dir, iteration,
                    Yt.cpu(), Y_best.cpu() if Y_best is not None else None,
                    f_best, lb, history, verbose
                )

            # Convergence
            converged = rel_gap <= gap_threshold and iteration >= 10
            if converged:
                # R: continue if best-objective dropped > gap_threshold over last ~5 iters
                look_back_iter = max(2, iteration - 5)
                look_back_idx = look_back_iter - start_iteration
                still_improving = False
                if 0 <= look_back_idx < len(history['upper_bound']):
                    f_old = history['upper_bound'][look_back_idx]
                    if f_old is not None and abs(f_best) > 1e-10:
                        if (f_old - f_best) / abs(f_best) >= gap_threshold:
                            still_improving = True
                if still_improving:
                    lb = float('-inf')
                    if verbose:
                        print(f"Iter {iteration}: resetting LB, still improving")
                else:
                    if verbose:
                        print(f"Converged at iteration {iteration}")
                    break
            if step <= 1e-5:
                if verbose:
                    print(f"Step size too small at iteration {iteration}")
                break

            # Update  (in-place lerp)
            Yt.lerp_(Yt_h, step)

        # ============================================================
        # 5. Store results
        # ============================================================
        self.solution = Y_best.cpu().numpy()

        weights = np.zeros((S, K), dtype=np.float32)
        for k in range(K):
            idx_t = major_idx_tensors[k]
            weights[:, k] = Y_best[idx_t].sum(dim=0).cpu().numpy()

        self.weights = weights
        self.history = history

        if verbose:
            print(f"\nDone. Final obj: {f_best:.4f}")
            if use_gpu:
                print(f"Peak GPU mem: {torch.cuda.max_memory_allocated()/1024**2:.0f}MB")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def _save_checkpoint(self, ckpt_dir, iteration, Yt, Y_best, f_best, lb, history, verbose):
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        path = Path(ckpt_dir) / f"checkpoint_iter_{iteration}.pkl"
        ckpt = {
            'iteration': iteration,
            'Yt': Yt.numpy() if torch.is_tensor(Yt) else Yt,
            'Y_best': Y_best.numpy() if Y_best is not None and torch.is_tensor(Y_best) else Y_best,
            'f_best': f_best, 'lb': lb,
            'history': history,
            'solution': self.solution,
        }
        with open(path, 'wb') as f:
            pickle.dump(ckpt, f)
        if verbose:
            print(f"  checkpoint → {path}")

    def _load_checkpoint(self, path, verbose):
        with open(path, 'rb') as f:
            ckpt = pickle.load(f)
        self.solution = ckpt['Y_best']
        self.history = ckpt['history']
        if verbose:
            print(f"Resumed from {path} (iter {ckpt['iteration']})")
        return ckpt['iteration'] + 1

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    def get_weights(self, level: Optional[str] = None, normalize: bool = True) -> pd.DataFrame:
        """
        Per-spot cell-type weights, aggregated to the given cell type level.

        Parameters
        ----------
        level : str, optional
            A column name from ref.uns['level_keys']. Defaults to the
            coarsest level. Finer levels are computed lazily on demand 
            from the finest-grained solution.
        normalize : bool
            Normalize each spot's weights to sum to 1.

        Returns
        -------
        pd.DataFrame
            Spots (index) x cell types at the requested level (columns).
        """
        if self.weights is None:
            raise ValueError("Not fitted yet – call fit() first.")
        clusters = _clusters_at_level(self.ref, level)
        cell_types = list(clusters.keys())

        if level is None or level == self.ref.uns['level_keys'][0]:
            w = self.weights.copy()
        else:
            w = np.zeros((self.solution.shape[1], len(cell_types)), dtype=np.float32)
            for k, ct in enumerate(cell_types):
                w[:, k] = self.solution[clusters[ct]].sum(axis=0)

        if normalize:
            rs = w.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1
            w = w / rs

        return pd.DataFrame(w, index=self.spatial.obs_names, columns=cell_types)

    def get_cell_types(self, level: Optional[str] = None) -> list:
        """Cell-type labels at the given hierarchy level (defaults to coarsest)."""
        return list(_clusters_at_level(self.ref, level).keys())


# ======================================================================
# Module-level helpers
# ======================================================================

def _safe_log2(x: torch.Tensor) -> torch.Tensor:
    """log2 with NaN/±inf replaced, matching R's safelog2: NaN -> 0, ±inf -> -20."""
    out = torch.log2(x)
    return torch.nan_to_num(out, nan=0.0, posinf=-20.0, neginf=-20.0)


_ENV_MIN = 1e-2
_ENV_SLOPE = 0.25 / _ENV_MIN
_ENV_THRESHOLD = 4 * _ENV_MIN ** 2


def _sqrt_env(v: torch.Tensor) -> torch.Tensor:
    """sqrt clamped near zero with linear envelope (matches R sqrt_env)."""
    return torch.where(v < _ENV_THRESHOLD, _ENV_SLOPE * v + _ENV_MIN, v.sqrt())


def _sqrt_env_grad(v: torch.Tensor) -> torch.Tensor:
    """Gradient of sqrt_env (matches R sqrt_env_grad)."""
    return torch.where(
        v < _ENV_THRESHOLD,
        torch.full_like(v, _ENV_SLOPE),
        0.5 / (v.sqrt() + 1e-10),
    )
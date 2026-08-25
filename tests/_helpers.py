"""Shared synthetic-data builders reused across test_preprocessing.py and
test_core.py. Not a test module itself -- no tests live here.
"""

import numpy as np
import pandas as pd
from anndata import AnnData


def _make_expression(n_cells, n_genes, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(1, 10, size=(n_cells, n_genes)).astype(np.float64)


def _make_obs(subtype_sizes):
    """
    subtype_sizes : dict mapping major type name to a list of subtype cell
    counts, e.g. {"A": [40, 40, 20]} makes major type "A" with subtypes
    "A_0", "A_1", "A_2" of the given sizes.
    """
    majors = []
    subtypes = []
    for major, sizes in subtype_sizes.items():
        for i, n in enumerate(sizes):
            majors.extend([major] * n)
            subtypes.extend([f"{major}_{i}"] * n)
    return pd.DataFrame({"major": majors, "subtype": subtypes})


def _make_ref_adata(obs, n_genes=20, seed=0):
    """Wrap a given obs DataFrame (built via _make_obs or inline) into an AnnData."""
    obs = obs.reset_index(drop=True)
    obs.index = obs.index.astype(str)
    X = _make_expression(len(obs), n_genes, seed=seed)
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_genes)])
    return AnnData(X=X, obs=obs, var=var)


def _make_spatial_adata(n_spots, n_genes, seed=0):
    X = _make_expression(n_spots, n_genes, seed=seed)
    adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(n_spots)]))
    adata.var_names = [f"gene{i}" for i in range(n_genes)]
    adata.obsm["spatial"] = np.random.default_rng(seed).uniform(0, 10, size=(n_spots, 2))
    return adata


def _make_clustered_spatial_adata(n_clusters, spots_per_cluster, n_genes=5, cluster_spacing=1000.0, jitter=0.3, seed=0):
    """
    Spots in tight, well-separated clusters. Every spot in a cluster shares
    an identical expression profile (cosine similarity 1.0 to its
    cluster-mates), so which pairs form is governed purely by spatial
    radius, not by expression-threshold luck.
    """
    rng = np.random.default_rng(seed)
    coords_parts = []
    X_parts = []
    for c in range(n_clusters):
        anchor = np.array([c * cluster_spacing, 0.0])
        coords_parts.append(anchor + rng.uniform(-jitter, jitter, size=(spots_per_cluster, 2)))
        base = _make_expression(1, n_genes, seed=seed * 100 + c)
        X_parts.append(np.repeat(base, spots_per_cluster, axis=0))
    coords = np.vstack(coords_parts)
    X = np.vstack(X_parts)
    n_spots = X.shape[0]
    adata = AnnData(X=X, obs=pd.DataFrame(index=[str(i) for i in range(n_spots)]))
    adata.var_names = [f"gene{i}" for i in range(n_genes)]
    adata.obsm["spatial"] = coords
    return adata

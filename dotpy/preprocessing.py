"""
Preprocessing utilities for DOT algorithm - R-compatible version

Memory-efficient implementation with sparse matrix support.
"""

import heapq
import warnings

import numpy as np
import pandas as pd
from typing import Callable, List, Optional, Dict, Tuple, Union
from anndata import AnnData
from scipy.sparse import issparse, csr_matrix, vstack
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import normalize as sk_normalize
from sklearn.neighbors import NearestNeighbors

from ._exceptions import find_stack_level

from ._exceptions import find_stack_level


def check_subtype_consistency(
    obs: pd.DataFrame,
    level_keys: List[str],
    depth: Optional[int] = None,
) -> None:
    """
    Validate that a set of hierarchical cell type annotation columns forms a unique
    nested hierarchy: each label at a finer level maps to exactly one
    label at coarser levels.

    Parameters
    ----------
    obs : pd.DataFrame
        Table containing the annotation columns to check, e.g. adata.obs.
    level_keys : list of str
        Column names in obs, ordered from coarsest (e.g. major cell type)
        to finest (e.g. cell state). Must have at least 2 entries.
    depth : int, optional
        Number of levels (counted from the coarsest) to validate; must be
        >= 2, or None to validate every level given (default).

    Raises
    ------
    ValueError
        If fewer than 2 levels are given/requested, if a level_keys entry
        is missing from obs, if a checked column contains missing (NaN)
        values, or if a label at one level maps to more than one label at
        the immediately coarser level.
    """
    if len(level_keys) < 2:
        raise ValueError(
            f"level_keys must have at least 2 entries to check hierarchy "
            f"consistency, got {len(level_keys)}."
        )

    if depth is None:
        depth = len(level_keys)
    if not (2 <= depth <= len(level_keys)):
        raise ValueError(
            f"depth must be between 2 and len(level_keys)={len(level_keys)}, "
            f"got {depth}."
        )

    checked_keys = level_keys[:depth]

    missing = [key for key in checked_keys if key not in obs.columns]
    if missing:
        raise ValueError(
            f"level_keys entries not found in obs.columns: {missing}. "
            f"Available columns: {list(obs.columns)}"
        )

    for key in checked_keys:
        if obs[key].isna().any():
            n_na = int(obs[key].isna().sum())
            raise ValueError(
                f"Column '{key}' has {n_na} missing (NaN) value(s). "
                f"check_subtype_consistency requires complete annotations "
                f"for every level being checked."
            )

    for coarse_key, fine_key in zip(checked_keys[:-1], checked_keys[1:]):
        n_parents = obs.groupby(fine_key, observed=True)[coarse_key].nunique()
        offenders = n_parents[n_parents > 1]
        if len(offenders) > 0:
            examples = []
            for label in offenders.index[:5]:
                parents = sorted(
                    obs.loc[obs[fine_key] == label, coarse_key].unique().tolist()
                )
                examples.append(f"  '{label}' -> {parents}")
            more = f" (and {len(offenders) - 5} more)" if len(offenders) > 5 else ""
            raise ValueError(
                f"Inconsistent hierarchy between '{coarse_key}' (coarser) and "
                f"'{fine_key}' (finer): {len(offenders)} label(s) in '{fine_key}' "
                f"map to more than one '{coarse_key}' label{more}:\n"
                + "\n".join(examples)
            )


def _select_kmeans_genes(
    ct_centroid: np.ndarray,
    major_centroids: np.ndarray,
    major_ratios: Dict[str, float],
    ct_name: str,
    th_logfold: float = 0.75,
    max_genes: int = 500
) -> np.ndarray:
    """Select genes for k-means clustering based on log-fold change."""
    all_types = list(major_ratios.keys())
    ct_idx = all_types.index(ct_name)
    other_types = [t for i, t in enumerate(all_types) if i != ct_idx]

    if len(other_types) == 0:
        return np.arange(len(ct_centroid))

    other_ratios_norm = np.array([major_ratios[t] for t in other_types])
    other_ratios_norm = other_ratios_norm / other_ratios_norm.sum()

    other_indices = [i for i, t in enumerate(all_types) if t in other_types]
    other_centroids = major_centroids[other_indices, :]

    other_avg = other_ratios_norm @ other_centroids
    logfc = np.log((ct_centroid + 1e-9) / (other_avg + 1e-9))

    passing = np.where(logfc > th_logfold)[0]

    if len(passing) == 0:
        return np.arange(len(ct_centroid))

    if len(passing) > max_genes:
        passing = passing[np.argsort(logfc[passing])[::-1][:max_genes]]

    return passing


def _kmeans_subcluster(
    X_ct: np.ndarray,
    gene_indices: np.ndarray,
    K: int,
    min_cells: float,
    random_state: int = 42
) -> np.ndarray:
    """K-means clustering with small cluster filtering."""
    if issparse(X_ct):
        X_subset = X_ct[:, gene_indices].toarray()
    else:
        X_subset = X_ct[:, gene_indices]

    if X_subset.shape[0] > 10000:
        km = MiniBatchKMeans(
            n_clusters=K,
            n_init=10,
            random_state=random_state,
            batch_size=1000,
            max_iter=300
        )
    else:
        km = KMeans(
            n_clusters=K,
            n_init=10,
            random_state=random_state,
            max_iter=300
        )

    labels = km.fit_predict(X_subset)

    unique_labels, counts = np.unique(labels, return_counts=True)
    noise_mask = counts < min_cells
    noise_clusters = unique_labels[noise_mask]

    if len(noise_clusters) > 0:
        labels = labels.copy()
        for nc in noise_clusters:
            labels[labels == nc] = -1

    return labels


def _default_k_heuristic(n_cells: int) -> float:
    """R-ported heuristic: a major type's natural subtype count from its cell count."""
    return 2 * np.log(n_cells) - 7


def _expected_k(n_cells: int, subcluster_size: int, k_heuristic: Callable[[int], float]) -> int:
    """Heuristic subtype count for n_cells, capped at subcluster_size and floored at 1."""
    return min(subcluster_size, max(1, int(np.round(k_heuristic(n_cells)))))


def _huntington_hill_apportion(weights: Dict[str, int], budget: int) -> Dict[str, int]:
    """
    Allocate `budget` discrete units across groups in `weights`, proportional
    to each group's weight, guaranteeing every group at least 1 unit.

    Implements the Huntington-Hill method
    (https://en.wikipedia.org/wiki/Huntington%E2%80%93Hill_method).
    """
    if not weights:
        raise ValueError("weights must not be empty.")
    if any(w <= 0 for w in weights.values()):
        raise ValueError(f"All weights must be positive, got {weights}.")
    if budget < len(weights):
        raise ValueError(
            f"budget ({budget}) must be >= the number of groups "
            f"({len(weights)}) so every group can get its guaranteed unit."
        )

    seats = {label: 1 for label in weights}

    def priority(label):
        s = seats[label]
        return weights[label] / (s * (s + 1)) ** 0.5

    heap = [(-priority(label), label) for label in weights]
    heapq.heapify(heap)

    for _ in range(budget - len(weights)):
        _, label = heapq.heappop(heap)
        seats[label] += 1
        heapq.heappush(heap, (-priority(label), label))

    return seats


def _capped_group_centroids(X, group_labels: np.ndarray, cap: int = 1000) -> Tuple[np.ndarray, Dict]:
    """Per-group centroid (subsample capped at `cap` cells) and true abundance ratio."""
    groups = np.unique(group_labels)

    candidate_indices = []
    candidate_types = []
    for g in groups:
        g_idx = np.where(group_labels == g)[0]
        if len(g_idx) > cap:
            g_idx = np.random.choice(g_idx, cap, replace=False)
        candidate_indices.extend(g_idx)
        candidate_types.extend([g] * len(g_idx))
    candidate_indices = np.array(candidate_indices)
    candidate_types = np.array(candidate_types)

    centroids_list = []
    ratios = {}
    for g in groups:
        g_mask = candidate_types == g
        if issparse(X):
            centroid = np.asarray(X[candidate_indices[g_mask]].mean(axis=0)).flatten()
        else:
            centroid = X[candidate_indices[g_mask]].mean(axis=0)
        centroids_list.append(centroid)
        ratios[g] = int((group_labels == g).sum())
    total = sum(ratios.values())
    ratios = {k: v / total for k, v in ratios.items()}

    return np.array(centroids_list), ratios


def kmeans_define_subtypes(
    X,
    annotations: np.ndarray,
    subcluster_size: int = 10,
    th_inner_logfold: float = 0.75,
    min_frac: float = 0.025,
    name_sep: str = "_",
    random_state: int = 42,
    verbose: bool = False,
    k_heuristic: Callable[[int], float] = _default_k_heuristic,
    max_cells_per_type: int = 10000,
    max_genes: int = 500,
    annotations_key: str = "major",
    subtype_key: str = "subtype",
) -> pd.DataFrame:
    """
    Assign each cell a subtype label by sub-clustering each major type with
    k-means.

    Parameters
    ----------
    X : array-like or sparse matrix
        Cell x gene expression matrix.
    annotations : np.ndarray
        Major type label for each cell (same length as X's first axis).
    subcluster_size : int
        Maximum number of subtypes per major type -- always applied as a
        cap on top of k_heuristic's result, regardless of which heuristic
        is used. Must be >= 1.
    th_inner_logfold : float
        Log-fold threshold for selecting genes used to find subtypes.
    min_frac : float
        Minimum fraction of a major type's cells a subtype must contain to
        be kept; smaller ones are dropped as noise. 0 disables dropping.
    name_sep : str
        Separator used to build subtype names from their major type and an
        index, e.g. f"{major_type}{name_sep}{i}".
    random_state : int
        Random seed for reproducibility.
    verbose : bool
        Print progress messages.
    k_heuristic : callable
        Maps a major type's (sampled) cell count to its natural subtype
        count, before the subcluster_size cap is applied. Defaults to the
        R-ported heuristic ``2 * log(n_cells) - 7``.
    max_cells_per_type : int
        Cap on how many of a major type's cells are used for clustering;
        types larger than this are randomly subsampled. Cells left out are
        not assigned a subtype. Must be >= 1.
    max_genes : int
        Gene narrowing only runs when the input has more than this many
        genes, and keeps at most this many when it does.
    annotations_key : str
        Column name for the input annotations in the returned DataFrame.
    subtype_key : str
        Column name for the newly assigned subtypes in the returned
        DataFrame.

    Returns
    -------
    pd.DataFrame
        Two columns, annotations_key and subtype_key, one row per cell in
        X/annotations. subtype_key is None for cells not assigned to any
        subtype.

    Raises
    ------
    ValueError
        If subcluster_size or max_cells_per_type is < 1, or if
        annotations_key equals subtype_key.

    Warns
    -----
    UserWarning
        If a major type has too few cells to sub-cluster, if all of a major
        type's candidate subtypes were dropped as noise, or if any cells
        were dropped as noise.
    """
    if subcluster_size < 1:
        raise ValueError(f"subcluster_size must be >= 1, got {subcluster_size}.")
    if max_cells_per_type < 1:
        raise ValueError(f"max_cells_per_type must be >= 1, got {max_cells_per_type}.")
    if annotations_key == subtype_key:
        raise ValueError(f"annotations_key and subtype_key must differ, both were '{annotations_key}'.")

    np.random.seed(random_state)

    n_genes = X.shape[1]
    labels_out = np.full(X.shape[0], None, dtype=object)

    major_types = np.unique(annotations)

    # Coarse per-major-type centroids, used only to pick marker-like genes
    # for clustering below -- skipped entirely if there aren't enough genes
    # to need narrowing down first.
    major_centroids = None
    major_ratios = None
    if n_genes > max_genes:
        major_centroids, major_ratios = _capped_group_centroids(X, annotations)

    for ct_pos, ct in enumerate(major_types):
        ct_indices = np.where(annotations == ct)[0]

        # Too few cells to form even one meaningful sub-cluster.
        if len(ct_indices) <= 1:
            warnings.warn(
                f"Major type '{ct}' has only {len(ct_indices)} cell(s); at "
                f"least 2 are needed to sub-cluster, so it has no subtype "
                f"assigned.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            continue

        # Bound clustering cost; cells left out simply get no subtype.
        sampled_indices = ct_indices
        if len(ct_indices) > max_cells_per_type:
            sampled_indices = np.random.choice(ct_indices, max_cells_per_type, replace=False)

        X_ct = X[sampled_indices]

        # Heuristic target subtype count, capped at subcluster_size.
        K = _expected_k(len(sampled_indices), subcluster_size, k_heuristic)

        # Skip clustering for too few cells for more than one subtype
        if K <= 1:
            labels_out[sampled_indices] = f"{ct}{name_sep}0"
            if verbose:
                print(f"  {ct}: single subtype '{ct}{name_sep}0' ({len(sampled_indices)} cells)")
            continue

        # Narrow down to marker-like genes before clustering
        kmeans_genes = np.arange(n_genes)
        if n_genes > max_genes:
            kmeans_genes = _select_kmeans_genes(
                ct_centroid=major_centroids[ct_pos],
                major_centroids=major_centroids,
                major_ratios=major_ratios,
                ct_name=ct,
                th_logfold=th_inner_logfold,
                max_genes=max_genes,
            )

        if verbose:
            print(f"  Clustering {len(sampled_indices)} '{ct}' cells into "
                  f"~{K} subtypes (using {len(kmeans_genes)} genes)...")

        labels = _kmeans_subcluster(
            X_ct=X_ct,
            gene_indices=kmeans_genes,
            K=K,
            min_cells=min_frac * len(sampled_indices),
            random_state=random_state,
        )

        valid_mask = labels >= 0
        n_dropped_cells = int((~valid_mask).sum())

        # Fall back to one subtype for the whole (sampled) major type.
        # if every candidate sub-cluster was too small to keep
        if valid_mask.sum() == 0:
            labels_out[sampled_indices] = f"{ct}{name_sep}0"
            warnings.warn(
                f"All candidate subtypes of major type '{ct}' were below "
                f"min_frac={min_frac} and dropped as noise; assigned a "
                f"single subtype '{ct}{name_sep}0' instead.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            continue

        # Name and assign each surviving sub-cluster; noise cells (-1) are
        # skipped, leaving them None in labels_out.
        unique_labels = np.unique(labels[valid_mask])
        for i, sc_label in enumerate(unique_labels):
            cell_mask = labels == sc_label
            labels_out[sampled_indices[cell_mask]] = f"{ct}{name_sep}{i}"

        if n_dropped_cells > 0:
            warnings.warn(
                f"Dropped {n_dropped_cells} cell(s) from major type '{ct}' "
                f"as noise (subtype(s) below min_frac={min_frac} of its "
                f"{len(sampled_indices)} sampled cells).",
                UserWarning,
                stacklevel=find_stack_level(),
            )

    return pd.DataFrame({
        annotations_key: annotations,
        subtype_key: pd.Series(labels_out, dtype=object),
    })


def plan_subtype_refinement(
    obs: pd.DataFrame,
    level_keys: List[str],
    subcluster_size: int = 10,
    min_frac: float = 0.025,
    k_heuristic: Callable[[int], float] = _default_k_heuristic,
    return_counts: bool = False,
    verbose: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Diagnose over-/under-clustering in a predefined subtype hierarchy
    against kmeans_define_subtypes's heuristic, and optionally compute how
    many further sub-clusters each existing finest-level label would be
    apportioned if under-clustered major types were refined.

    Parameters
    ----------
    obs : pd.DataFrame
        Table containing the annotation columns, e.g. adata.obs.
    level_keys : list of str
        Column names in obs, ordered from coarsest (e.g. major cell type)
        to finest. Must have at least 2 entries.
    subcluster_size : int
        Same meaning as in kmeans_define_subtypes. Used to compute the
        expected label count per coarsest-level group. Must be >= 1.
    min_frac : float
        Same meaning as in kmeans_define_subtypes. Used only to flag
        undersized labels below, never to drop them.
    k_heuristic : callable
        Same meaning as in kmeans_define_subtypes. Used to compute the
        expected label count per coarsest-level group.
    return_counts : bool
        Compute and return the per-finest-label DataFrame described below.
        When False, returns None and skips that computation entirely.
    verbose : bool
        Print a summary of finest-level label count, size range, and
        expected label count for every coarsest-level group.

    Returns
    -------
    pd.DataFrame or None
        None unless return_counts is True. One row per
        existing finest-level label, with columns level_keys,
        n_cells (cells with that label),
        major_type_fraction (n_cells as a fraction of its coarsest-level
        group's total cells, the same quantity min_frac is compared
        against),
        current_k (number of finest labels in corresponding coarsest-level group),
        expected_k (number of labels expected in that coarsest-level group,
        based on k_heuristic and subcluster_size), and budget
        (its Huntington-Hill-apportioned sub-cluster count if its major
        type were refined, always >= 1, and equal to 1 throughout a
        major type that isn't under-clustered).

    Raises
    ------
    ValueError
        If subcluster_size is < 1, or propagated from
        check_subtype_consistency.

    Warns
    -----
    UserWarning
        Once per call, for each direction, naming every coarsest-level
        group whose finest-level label count differs from what
        kmeans_define_subtypes would produce by default for that group's
        cell count (over-clustered and under-clustered reported
        separately). Once per call for coarsest-level groups with any
        finest-level label below min_frac of that group's cells, listing
        each affected group as undersized-label-count/total-label-count
        (see major_type_fraction, or return_counts, for which labels).
    """
    if subcluster_size < 1:
        raise ValueError(f"subcluster_size must be >= 1, got {subcluster_size}.")

    check_subtype_consistency(obs, level_keys)

    coarsest_key = level_keys[0]
    finest_key = level_keys[-1]

    row_blocks = []
    under = []
    over = []
    small_summary = []
    for coarse_val, group in obs.groupby(coarsest_key, observed=True):
        n_cells = len(group)
        expected_k = _expected_k(n_cells, subcluster_size, k_heuristic)

        sizes = group.groupby(finest_key, observed=True).size()
        n_labels = len(sizes)

        if n_labels > expected_k:
            over.append(coarse_val)
        if n_labels < expected_k:
            under.append(coarse_val)

        small = sizes[sizes < min_frac * n_cells]
        if len(small) > 0:
            small_summary.append(f"{coarse_val}: {len(small)}/{n_labels}")

        if verbose:
            print(
                f"  '{coarsest_key}'='{coarse_val}', '{finest_key}': "
                f"{n_labels} labels (expected ~{expected_k}), "
                f"sizes {int(sizes.min())}-{int(sizes.max())}, "
                f"{n_cells} cells"
            )

        if return_counts:
            budget_map = _huntington_hill_apportion(sizes.to_dict(), max(expected_k, n_labels))
            block = group[level_keys].drop_duplicates(subset=finest_key).reset_index(drop=True)
            block["n_cells"] = block[finest_key].map(sizes).astype(int)
            block["major_type_fraction"] = block["n_cells"] / n_cells
            block["current_k"] = n_labels
            block["expected_k"] = expected_k
            block["budget"] = block[finest_key].map(budget_map).astype(int)
            row_blocks.append(block)

    if under:
        warnings.warn(
            f"{len(under)} '{coarsest_key}' group(s) have fewer "
            f"'{finest_key}' labels than subcluster_size/k_heuristic would "
            f"produce by default: {under}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    if over:
        warnings.warn(
            f"{len(over)} '{coarsest_key}' group(s) have more "
            f"'{finest_key}' labels than subcluster_size/k_heuristic would "
            f"produce by default: {over}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    if small_summary:
        warnings.warn(
            f"{len(small_summary)} '{coarsest_key}' group(s) have "
            f"'{finest_key}' labels below min_frac={min_frac}:\n  " +
            "\n  ".join(small_summary),
            UserWarning,
            stacklevel=find_stack_level(),
        )

    if return_counts:
        return pd.concat(row_blocks, ignore_index=True)
    return None


def predefined_subtypes(
    obs: pd.DataFrame,
    level_keys: List[str],
    subcluster_size: int = 10,
    min_frac: float = 0.025,
    k_heuristic: Callable[[int], float] = _default_k_heuristic,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Adapt a predefined, N-level subtype hierarchy after checking it is
    consistent.

    Parameters
    ----------
    obs : pd.DataFrame
        Table containing the annotation columns, e.g. adata.obs.
    level_keys : list of str
        Column names in obs, ordered from coarsest (e.g. major cell type)
        to finest. Must have at least 2 entries.
    subcluster_size : int
        Same meaning as in kmeans_define_subtypes. Used only to compute
        the expected label count for the overclustering warning below.
        Does not cap or drop labels. Must be >= 1.
    min_frac : float
        Same meaning as in kmeans_define_subtypes. Used only to flag
        undersized labels below, never to drop them.
    k_heuristic : callable
        Same meaning as in kmeans_define_subtypes. Used only to compute
        the expected label count for the overclustering warning below.
    verbose : bool
        Print a summary of finest-level label count, size range, and
        expected label count for every coarsest-level group.

    Returns
    -------
    pd.DataFrame
        obs[level_keys], unchanged, with its original column names, order,
        and index.

    Raises
    ------
    ValueError
        If subcluster_size is < 1, or propagated from
        check_subtype_consistency if level_keys is invalid, a column is
        missing from obs, contains missing values, or a label maps to
        more than one label at a coarser level.

    Warns
    -----
    UserWarning
        Once, naming every coarsest-level group whose finest-level label
        count exceeds what kmeans_define_subtypes would produce by
        default for that group's cell count (and separately, once, for
        groups with fewer labels than that). Once more for coarsest-level
        groups with any finest-level label below min_frac of that group's
        cells, listing each affected group's undersized-label-count out
        of its total label count.
    """
    plan_subtype_refinement(
        obs, level_keys,
        subcluster_size=subcluster_size,
        min_frac=min_frac,
        k_heuristic=k_heuristic,
        return_counts=False,
        verbose=verbose,
    )
    return obs[level_keys].copy()


def refine_predefined_subtypes(
    X,
    obs: pd.DataFrame,
    level_keys: List[str],
    plan: pd.DataFrame,
    min_frac: float = 0.04,
    th_inner_logfold: float = 0.75,
    max_genes: int = 500,
    max_cells_per_label: int = 10000,
    name_sep: str = "_",
    random_state: int = 42,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Further sub-cluster the existing finest-level labels of under-clustered
    major types, using the budget from plan_subtype_refinement.

    For each major type with at least one label whose budget exceeds 1,
    genes are narrowed once for the whole major type (comparing it against
    every other major type, the same comparison kmeans_define_subtypes
    uses for its own top-level clustering) and that gene space is shared
    by every label being refined within it. Labels with budget == 1
    (including every label of a major type with none flagged) are passed
    through unchanged, aside from the naming suffix.

    Parameters
    ----------
    X : array-like or sparse matrix
        Cell x gene expression matrix, row-aligned with obs.
    obs : pd.DataFrame
        Table containing the annotation columns, e.g. predefined_subtypes's
        output.
    level_keys : list of str
        Column names in obs, ordered from coarsest to finest. Must match
        the level_keys plan was built from.
    plan : pd.DataFrame
        plan_subtype_refinement's output with return_counts=True: one row
        per existing finest-level label, including its budget.
    min_frac : float
        Minimum fraction of a label's sampled cells (after max_cells_per_label)
        a new sub-cluster must contain to be kept; smaller ones are dropped
        as noise. Never applied below an absolute floor of 10 cells,
        regardless of how small min_frac * sampled cells comes out.
    th_inner_logfold : float
        Log-fold threshold for narrowing to marker-like genes before
        clustering. Same meaning as in kmeans_define_subtypes.
    max_genes : int
        Gene narrowing before kmeans clustering only runs when X has more 
        than this many genes, and keeps at most this many when it does.
    max_cells_per_label : int
        Cap on how many of a label's cells are used for clustering; labels
        larger than this are randomly subsampled. Cells left out are not
        assigned a subtype.
    name_sep : str
        Separator used to build new subtype names, e.g.
        f"{old_label}{name_sep}{i}".
    random_state : int
        Random seed for reproducibility.
    verbose : bool
        Print progress messages.

    Returns
    -------
    pd.DataFrame
        obs[level_keys] with an additional column, level_keys[-1] +
        "_kmeans", holding the refined labels.

    Warns
    -----
    UserWarning
        If any candidate sub-cluster was dropped as noise, or if every
        candidate sub-cluster of a label was dropped (a single fallback
        subtype is assigned instead).
    """
    np.random.seed(random_state)

    coarsest_key = level_keys[0]
    finest_key = level_keys[-1]
    n_genes = X.shape[1]

    coarsest_values = obs[coarsest_key].values
    finest_values = obs[finest_key].values
    major_types = np.unique(coarsest_values)

    major_centroids = None
    major_ratios = None
    if plan["budget"].gt(1).any() and n_genes > max_genes:
        major_centroids, major_ratios = _capped_group_centroids(X, coarsest_values)
        if verbose:
            print(f"Preparing to refine {plan['budget'].gt(1).sum()} '{finest_key}' labels ")

    labels_out = np.full(X.shape[0], None, dtype=object)

    for ct_pos, mt in enumerate(major_types):
        group_plan = plan[plan[coarsest_key] == mt]

        # if no subclustering required -> passthrough
        if (group_plan["budget"] <= 1).all():
            for _, row in group_plan.iterrows():
                label = row[finest_key]
                labels_out[finest_values == label] = f"{label}{name_sep}0"
            continue

        # Narrow down to marker-like genes once for the whole major type.
        gene_indices = np.arange(n_genes)
        if n_genes > max_genes:
            gene_indices = _select_kmeans_genes(
                ct_centroid=major_centroids[ct_pos],
                major_centroids=major_centroids,
                major_ratios=major_ratios,
                ct_name=mt,
                th_logfold=th_inner_logfold,
                max_genes=max_genes,
            )

        # for each finest-level label, sub-cluster it into its budgeted number of subtypes
        for _, row in group_plan.iterrows():
            label = row[finest_key]
            budget = row["budget"]
            label_indices = np.where(finest_values == label)[0]

            # Skip clustering for labels with budget 1, just rename them with the suffix.
            if budget == 1:
                labels_out[label_indices] = f"{label}{name_sep}0"
                continue

            # Bound clustering cost; cells left out simply get no subtype.
            sampled_indices = label_indices
            if len(label_indices) > max_cells_per_label:
                sampled_indices = np.random.choice(label_indices, max_cells_per_label, replace=False)

            X_label = X[sampled_indices]

            if verbose:
                print(f"  Clustering {len(sampled_indices)} '{label}' cells into "
                      f"~{budget} subtypes (using {len(gene_indices)} genes)...")

            sub_labels = _kmeans_subcluster(
                X_ct=X_label,
                gene_indices=gene_indices,
                K=budget,
                min_cells=max(min_frac * len(sampled_indices), 10),
                random_state=random_state,
            )

            valid_mask = sub_labels >= 0
            n_dropped_cells = int((~valid_mask).sum())

            # Fall back to one subtype for the whole label (not just the
            # sampled cells) if every candidate sub-cluster was too small
            # to keep -- no clustering distinction survives to preserve,
            # so including cells left out by max_cells_per_label only
            # makes the resulting single centroid less noisy.
            if valid_mask.sum() == 0:
                labels_out[label_indices] = f"{label}{name_sep}0"
                warnings.warn(
                    f"All candidate subtypes of '{label}' were below "
                    f"min_frac={min_frac} and dropped as noise; assigned a "
                    f"single subtype '{label}{name_sep}0' instead.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )
                continue

            # Name and assign each surviving sub-cluster; noise cells (-1)
            # are skipped, leaving them None in labels_out.
            unique_sub_labels = np.unique(sub_labels[valid_mask])
            for i, sc_label in enumerate(unique_sub_labels):
                cell_mask = sub_labels == sc_label
                labels_out[sampled_indices[cell_mask]] = f"{label}{name_sep}{i}"

            if n_dropped_cells > 0:
                warnings.warn(
                    f"Dropped {n_dropped_cells} cell(s) from '{label}' as "
                    f"noise (subtype(s) below min_frac={min_frac} of its "
                    f"{len(sampled_indices)} sampled cells).",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )

    result = obs[level_keys].copy()
    result[f"{finest_key}_kmeans"] = pd.Series(labels_out, index=obs.index, dtype=object)
    return result


def summarize_subtypes(X, labels: pd.DataFrame, verbose: bool = False) -> Dict:
    """
    Aggregate cells into per-subtype centroids from a subtype hierarchy.

    Parameters
    ----------
    X : array-like or sparse matrix
        Cell x gene expression matrix, row-aligned with labels.
    labels : pd.DataFrame
        Subtype hierarchy for each cell, as returned by
        kmeans_define_subtypes or predefined_subtypes: one column per
        level, ordered from coarsest to finest. Cells with a missing
        finest-level label are excluded.
    verbose : bool
        Print a summary of how many cells and groups were aggregated.

    Returns
    -------
    dict
        'centroids' : mean expression profile per surviving finest-level
        group.
        'hierarchy' : labels' columns for each surviving group, aligned
        with 'centroids' rows.
        'ratios' : fraction of cells per coarsest-level group, restricted
        to groups with at least one surviving cell.

    Raises
    ------
    ValueError
        Propagated from check_subtype_consistency if labels' columns are
        inconsistent among cells with a finest-level label.

    Warns
    -----
    UserWarning
        For any finest-level group with fewer than 3 cells.
    """
    coarsest_key = labels.columns[0]
    finest_key = labels.columns[-1]

    valid_mask = labels[finest_key].notna().to_numpy()
    X_valid = X[valid_mask]
    labels_valid = labels[valid_mask].reset_index(drop=True)

    check_subtype_consistency(labels_valid, list(labels_valid.columns))

    centroids_list = []
    hierarchy_rows = []
    for label, group in labels_valid.groupby(finest_key, observed=True):
        idx = group.index.to_numpy()

        if len(idx) < 3:
            warnings.warn(
                f"'{finest_key}'='{label}' has only {len(idx)} cell(s); "
                f"centroids from fewer than 3 cells may be unreliable.",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        if issparse(X_valid):
            centroid = np.asarray(X_valid[idx].mean(axis=0)).flatten()
        else:
            centroid = X_valid[idx].mean(axis=0)
        centroids_list.append(centroid)
        hierarchy_rows.append(group.iloc[0,:])

    if issparse(X):
        centroids = vstack([csr_matrix(c) for c in centroids_list])
    else:
        centroids = np.array(centroids_list)

    hierarchy = pd.DataFrame(hierarchy_rows).reset_index(drop=True)

    # Ratios use each coarsest-level group's full original cell count (not
    # reduced by finest-level drops within it), restricted to groups with
    # at least one surviving cell.
    full_counts = labels[coarsest_key].value_counts()
    surviving = full_counts[full_counts.index.isin(labels_valid[coarsest_key].unique())]
    ratios = (surviving / surviving.sum()).to_dict()

    if verbose:
        print(
            f"Summarized {len(labels_valid)} cells into "
            f"{len(centroids_list)} '{finest_key}' groups across "
            f"{len(ratios)} '{coarsest_key}' groups."
        )

    return {"centroids": centroids, "hierarchy": hierarchy, "ratios": ratios}


def _de_scores_logfc_rank(centroids: np.ndarray) -> np.ndarray:
    """R-style median-rank log-fold-change gene scores; lower is more distinctive."""
    C, G = centroids.shape
    centroids = centroids + 1e-9

    gene_scores = np.zeros((C, G), dtype=np.float32)
    for i in range(C):
        this_ct = np.tile(centroids[i:i + 1, :], (C - 1, 1))
        other_ct = np.delete(centroids, i, axis=0)
        logfc = np.log(this_ct / other_ct)

        ranks = np.empty_like(logfc)
        for j in range(C - 1):
            ranks[j, :] = G - np.argsort(np.argsort(logfc[j, :]))

        gene_scores[i, :] = np.median(ranks, axis=0)

    return gene_scores


_DE_SCORE_METHODS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "logfc_rank": _de_scores_logfc_rank,
}


def select_de_genes(
    centroids,
    max_genes: int = 5000,
    method: Union[str, Callable[[np.ndarray], np.ndarray]] = "logfc_rank",
    return_scores: bool = False,
    verbose: bool = False,
):
    """
    Select the most differentially expressed genes across subtype centroids.

    Parameters
    ----------
    centroids : array-like or sparse matrix
        Subtype centroids, shape (C, G): one row per subtype, one column
        per gene.
    max_genes : int
        Maximum number of genes to select.
    method : str or callable
        The name of a built-in method, or a custom scoring callable. 
        'logfc_rank' (the default R-style method) is currently
        the only built-in method implemented. A callable takes the dense
        (C, G) centroids and returns a (C, G) float array of per-subtype,
        per-gene scores, where lower means more distinctive. It must not
        mutate its input.
    return_scores : bool
        Also return the (C, G) score matrix used for selection.
    verbose : bool
        Print progress messages.

    Returns
    -------
    np.ndarray
        Indices of the selected genes.
    np.ndarray, optional
        The (C, G) score matrix used for selection, if return_scores is
        True. None if max_genes already covers every gene, since no
        scoring took place.

    Raises
    ------
    ValueError
        If method is a string not found in the scoring method registry.
    """
    n_genes = centroids.shape[1]

    if n_genes <= max_genes:
        top_genes = np.arange(n_genes)
        return (top_genes, None) if return_scores else top_genes

    if isinstance(method, str):
        if method not in _DE_SCORE_METHODS:
            raise ValueError(f"Unknown method '{method}'. Available: {list(_DE_SCORE_METHODS)}.")
        scorer = _DE_SCORE_METHODS[method]
    else:
        scorer = method

    centroids_dense = centroids.toarray() if issparse(centroids) else np.asarray(centroids)

    if verbose:
        method_name = method if isinstance(method, str) else getattr(method, "__name__", "custom")
        print(
            f"Computing gene scores ({method_name}) for {centroids_dense.shape[0]} "
            f"clusters, {n_genes} genes..."
        )

    gene_scores = scorer(centroids_dense)
    top_genes = np.argsort(gene_scores.min(axis=0))[:max_genes]

    if verbose:
        print(f"Selected {len(top_genes)} DE genes")

    return (top_genes, gene_scores) if return_scores else top_genes


def _warn_mt_genes(adata: AnnData, context: str) -> None:
    """
    Warn (with per-prefix gene counts) if and how many MT-/HLA-/RPL-prefixed genes are
    present in the AnnData. These genes are not removed automatically.
    """
    var_names = adata.var_names
    n_mt = int(var_names.str.startswith('MT-').sum())
    n_hla = int(var_names.str.startswith('HLA-').sum())
    n_rpl = int(var_names.str.startswith('RPL').sum())
    if n_mt or n_hla or n_rpl:
        warnings.warn(
            f"Data contains {n_mt} MT-, {n_hla} HLA-, {n_rpl} RPL-prefixed "
            f"gene(s) out of {adata.shape[1]} total. They are not removed "
            f"automatically -- filter them yourself first if they might bias "
            f"{context} (pass warn_mt=False to silence this message).",
            UserWarning,
            stacklevel=find_stack_level(),
        )


def validate_reference_input(
    adata: AnnData,
    cell_type_key: Union[str, List[str]],
    max_input_genes: int,
    warn_mt: bool,
    check_counts: bool,
    check_nonnegative: bool,
) -> None:
    """
    Validate that adata is ready for reference aggregation, without modifying
    adata.

    QC filtering, MT/HLA/RPL removal, and HVG selection are left to the caller
    before this function is invoked. Called automatically by setup_reference(),
    call it directly yourself if you are running the individual preprocessing
    steps rather than the wrapper.

    Parameters
    ----------
    adata : AnnData
        Reference single-cell data to validate.
    cell_type_key : str or list of str
        Key(s) in adata.obs expected to contain cell type annotations. A
        single key or a list of keys are both checked the same way, every
        one of them.
    max_input_genes : int
        Raise if adata has more genes than this.
    warn_mt : bool
        Warn (not raise) if MT-/HLA-/RPL-prefixed genes are present.
    check_counts : bool
        Raise if adata.X does not look like raw (integer-valued) counts.
    check_nonnegative : bool
        Raise if adata.X contains negative values.

    Raises
    ------
    ValueError
        If any of the checks above fail.
    """
    cell_type_keys = [cell_type_key] if isinstance(cell_type_key, str) else cell_type_key
    for key in cell_type_keys:
        if key not in adata.obs.columns:
            raise ValueError(
                f"cell_type_key '{key}' not found in adata.obs. "
                f"Available columns: {list(adata.obs.columns)}"
            )
        if adata.obs[key].isna().any():
            n_na = int(adata.obs[key].isna().sum())
            raise ValueError(
                f"cell_type_key '{key}' has {n_na} missing (NaN) value(s). "
                "Remove or annotate these cells before calling setup_reference()."
            )

    X = adata.X
    data = X.data if issparse(X) else np.asarray(X).ravel()
    if check_nonnegative and data.size and (data < 0).any():
        raise ValueError(
            "adata.X contains negative values. setup_reference() expects raw "
            "(non-negative) counts, not scaled/z-scored data. If this is "
            "expected (e.g. scaled spatial proteomics data), set "
            "check_nonnegative=False. "
        )
    if check_counts and data.size and not np.allclose(data, np.round(data)):
        raise ValueError(
            "adata.X does not look like raw counts (non-integer values found). "
            "setup_reference() expects raw counts by default. If this is expected "
            "(e.g. background-corrected data), pass check_counts=False."
        )

    empty_cells = int((np.asarray(X.sum(axis=1)).ravel() == 0).sum())
    if empty_cells > 0:
        raise ValueError(
            f"{empty_cells} cell(s) have zero total counts. Run "
            "sc.pp.filter_cells(adata, min_counts=1) (or similar) before calling "
            "setup_reference()."
        )
    empty_genes = int((np.asarray(X.sum(axis=0)).ravel() == 0).sum())
    if empty_genes > 0:
        raise ValueError(
            f"{empty_genes} gene(s) have zero total counts across all cells. Run "
            "sc.pp.filter_genes(adata, min_cells=1) (or similar) before calling "
            "setup_reference()."
        )

    if warn_mt:
        _warn_mt_genes(adata, context="sub-clustering")

    if adata.shape[1] > max_input_genes:
        raise ValueError(
            f"adata has {adata.shape[1]} genes, exceeding max_input_genes="
            f"{max_input_genes}. Sub-clustering and DE-gene ranking do not scale "
            "well past this many input genes -- subset genes yourself first (e.g. "
            "sc.pp.highly_variable_genes) or raise max_input_genes if you accept "
            "the extra compute cost."
        )


def setup_reference(
    adata: AnnData,
    cell_type_key: Union[str, List[str]],
    subcluster_size: int = 10,
    max_genes: int = 5000,
    max_input_genes: int = 5000,
    th_inner_logfold: float = 0.75,
    min_frac: float = 0.025,
    refine_undersized: bool = False,
    random_state: int = 42,
    warn_mt: bool = True,
    check_counts: bool = True,
    check_nonnegative: bool = True,
    kws_kmeans: Optional[Dict] = None,
    kws_predefined: Optional[Dict] = None,
    kws_refine: Optional[Dict] = None,
    kws_de_genes: Optional[Dict] = None,
    verbose: bool = False,
) -> AnnData:
    """
    Aggregate and sub-cluster a reference single-cell RNA-seq dataset for DOT
    (R-compatible algorithm).

    This does not run QC filtering, MT/HLA/RPL removal, or HVG selection --
    those are standard scanpy steps left to the caller. adata is expected to
    already be filtered (no empty cells/genes), with raw counts in .X (for single-cell RNA-seq data).

    Parameters
    ----------
    adata : AnnData
        Reference single-cell data, pre-filtered, with raw (positive) counts in .X.
    cell_type_key : str or list of str
        Column(s) in adata.obs with the cell type hierarchy, ordered
        coarsest to finest. A single column (as a str, or a list with one
        entry) means subtypes are discovered with k-means; a list with two
        or more entries means subtypes are taken as given via
        predefined_subtypes.
    subcluster_size : int
        Maximum number of subtypes per cell type. Caps clustering directly
        on the k-means path; used as the reference cap for the
        overclustering warning on the predefined path.
    max_genes : int
        Maximum number of DE genes to keep in the output.
    max_input_genes : int
        Maximum number of genes adata is allowed to have on input; raises if
        exceeded, since sub-clustering/DE-ranking cost grows with gene count.
        Independent of max_genes -- run your own HVG selection first if you
        need to go above this.
    th_inner_logfold : float
        Log-fold threshold for gene selection in sub-clustering (k-means
        path only).
    min_frac : float
        Minimum fraction of a cell type's cells a subtype must contain;
        smaller ones are dropped as noise on the k-means path, or flagged
        (never dropped) on the predefined path. 0 disables k-means dropping.
    refine_undersized : bool
        Predefined path only. If True, major types whose finest-level
        label count falls short of subcluster_size/k_heuristic's expected
        count are further sub-clustered with k-means, using budgets from
        plan_subtype_refinement.
    random_state : int
        Random seed for reproducibility (k-means path only).
    warn_mt : bool
        Warn (with per-prefix gene counts) if MT-/HLA-/RPL-prefixed genes are
        present in the AnnData. They are not removed automatically.
    check_counts : bool
        Check that adata.X looks like raw (integer-valued) counts; set this
        False to allow non-integer values, e.g. for background-corrected data.
    check_nonnegative : bool
        Check that adata.X has no negative values; set this False for
        inherently scaled/centered data, e.g. spatial proteomics. Note this
        only lifts the input check -- it does not change the sub-clustering
        gene-selection or DE-ranking math (_select_kmeans_genes,
        select_de_genes), which compute log-fold-changes and assume
        non-negative values. With negative input those can silently produce
        NaNs (via log of a non-positive ratio) rather than raising, so treat
        this as a known limitation, not a validated code path, until that
        math is revisited.
    kws_kmeans : dict, optional
        Extra keyword arguments forwarded to kmeans_define_subtypes()
        (e.g. k_heuristic, max_cells_per_type, name_sep); see its
        docstring. Only used on the k-means path.
    kws_predefined : dict, optional
        Extra keyword arguments forwarded to plan_subtype_refinement()
        (e.g. k_heuristic); see its docstring. Only used on the predefined
        path.
    kws_refine : dict, optional
        Extra keyword arguments forwarded to refine_predefined_subtypes()
        (e.g. min_frac, max_genes, max_cells_per_label, name_sep); see its
        docstring. Only used when refine_undersized is True. Its
        max_cells_per_label is analogous to kmeans_define_subtypes's
        max_cells_per_type, but scoped to each existing finest-level label
        rather than each major type. min_frac is set to 0.04 by default,
        and requires at least 10 cells per resulting candidate sub-cluster,
        which is stricter than the default 0.025 min_frac on the k-means.
    kws_de_genes : dict, optional
        Extra keyword arguments forwarded to select_de_genes() (e.g.
        method, return_scores); see its docstring. Used on both paths.
    verbose : bool
        Print progress messages.

    Returns
    -------
    AnnData
        One row per subtype centroid. X holds the centroid x DE-gene
        matrix, obs holds the subtype hierarchy (one column per level,
        coarsest to finest), var_names holds the DE genes, uns['ratios']
        holds each coarsest-level group's cell fraction, and
        uns['level_keys'] holds obs's hierarchy column names in the same
        coarsest-to-finest order (an explicit record of the order, since
        obs itself may later gain unrelated columns from other tools).
        On the predefined path (cell_type_key has 2+ entries),
        uns['subtype_plan'] holds plan_subtype_refinement's per-label
        DataFrame. When refine_undersized is also True, it additionally
        has an n_subtypes_made column recording how many sub-clusters
        each existing label actually produced (as opposed to budget, its
        target before clustering was attempted) -- absent when
        refine_undersized is False, since nothing was actually
        clustered. Not present on the k-means path.
    """
    if verbose:
        print("=" * 60)
        print("DOT Reference Preprocessing (R-compatible)")
        print("=" * 60)
        print(f"Input shape: {adata.shape}")

    kws_kmeans = kws_kmeans or {}
    kws_predefined = kws_predefined or {}
    kws_refine = kws_refine or {}
    kws_de_genes = kws_de_genes or {}

    keys = [cell_type_key] if isinstance(cell_type_key, str) else list(cell_type_key)
    coarsest_key = keys[0]

    validate_reference_input(
        adata,
        cell_type_key=keys,
        max_input_genes=max_input_genes,
        warn_mt=warn_mt,
        check_counts=check_counts,
        check_nonnegative=check_nonnegative,
    )

    X = adata.X
    genes = adata.var_names.values

    if verbose:
        print("\nDefining subtypes...")

    plan = None
    if len(keys) == 1:
        annotations = adata.obs[coarsest_key].values.astype(str)
        labels = kmeans_define_subtypes(
            X, annotations,
            subcluster_size=subcluster_size,
            th_inner_logfold=th_inner_logfold,
            min_frac=min_frac,
            random_state=random_state,
            verbose=verbose,
            annotations_key=coarsest_key,
            **kws_kmeans,
        )
    else:
        plan = plan_subtype_refinement(
            adata.obs, keys,
            subcluster_size=subcluster_size,
            min_frac=min_frac,
            return_counts=True,
            verbose=verbose,
            **kws_predefined,
        )
        if refine_undersized:
            labels = refine_predefined_subtypes(
                X, adata.obs[keys].copy(), keys, plan,
                th_inner_logfold=th_inner_logfold,
                random_state=random_state,
                verbose=verbose,
                **kws_refine,
            )
            finest_key = keys[-1]
            n_subtypes_made = labels.groupby(finest_key)[f"{finest_key}_kmeans"].nunique()
            plan["n_subtypes_made"] = plan[finest_key].map(n_subtypes_made).astype(int)

            if verbose:
                n_before, n_after = len(plan), int(plan["n_subtypes_made"].sum())
                print(f"\nAdded {n_after - n_before} subclusters to finest cell "
                      f"type levels ({n_before} -> {n_after}).")
        else:
            labels = adata.obs[keys].copy()

    if verbose:
        print("\nSummarizing subtypes into centroids...")

    summary = summarize_subtypes(X, labels, verbose=verbose)

    if verbose:
        print("\nSelecting differentially expressed genes...")

    de_result = select_de_genes(summary['centroids'], max_genes=max_genes, verbose=verbose, **kws_de_genes)
    if kws_de_genes.get('return_scores'):
        de_genes, de_scores = de_result
    else:
        de_genes, de_scores = de_result, None
    X_subset = summary['centroids'][:, de_genes]

    obs = summary['hierarchy']
    obs.index = summary['hierarchy'][summary['hierarchy'].columns[-1]]
    obs.index.name = None

    var = pd.DataFrame(index=genes[de_genes])
    ref_adata = AnnData(X=X_subset, obs=obs, var=var)
    if de_scores is not None:
        ref_adata.uns['de_scores'] = de_scores
    ref_adata.uns['ratios'] = summary['ratios']
    ref_adata.uns['level_keys'] = list(obs.columns)
    if plan is not None:
        ref_adata.uns['subtype_plan'] = plan

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Reference prepared:")
        print(f"  - {X_subset.shape[0]} sub-clusters")
        print(f"  - {X_subset.shape[1]} genes")
        if issparse(X_subset):
            sparsity = 1 - X_subset.nnz / (X_subset.shape[0] * X_subset.shape[1])
            print(f"  - Sparsity: {sparsity:.2%}")
        print(f"{'=' * 60}")

    return ref_adata


def _validate_spatial_input(
    adata: AnnData,
    warn_mt: bool,
) -> None:
    """
    Validate/warn on spatial input before processing. Mirrors
    validate_reference_input()
    """
    if warn_mt:
        _warn_mt_genes(adata, context="the spatial similarity computation")


def _symmetric_pairs_matrix(
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    weights: np.ndarray,
    n: int,
) -> csr_matrix:
    """
    Build a symmetric spot-by-spot sparse matrix from a one-directional
    edge list (each pair listed once, with i_idx < j_idx).
    """
    return csr_matrix(
        (
            np.concatenate([weights, weights]),
            (np.concatenate([i_idx, j_idx]), np.concatenate([j_idx, i_idx])),
        ),
        shape=(n, n),
    )


def setup_spatial(
    adata: AnnData,
    spatial_key: str = 'spatial',
    th_spatial: float = 0.84,
    th_nonspatial: float = 0.0,
    th_gene_low: float = 0.01,
    th_gene_high: float = 0.99,
    warn_mt: bool = True,
    radius: str = 'auto',
    verbose: bool = False,
    copy: bool = True
) -> AnnData:
    """
    Process spatial transcriptomics data.

    Parameters
    ----------
    adata : AnnData
        Spatial data with counts in .X
    spatial_key : str
        Key in adata.obsm containing spatial coordinates
    th_spatial : float
        Cosine similarity threshold for spatial pairs
    th_nonspatial : float
        Threshold for non-spatial pairs (0 to disable)
    th_gene_low : float
        Minimum fraction of spots a gene must be expressed in
    th_gene_high : float
        Maximum fraction of spots a gene can be expressed in
    warn_mt : bool
        Warn (with per-prefix gene counts) if MT-/HLA-/RPL-prefixed genes are
        present in the AnnData. They are not removed automatically.
    radius : str or float
        Spatial radius ('auto' or numeric value)
    verbose : bool
        Print progress
    copy : bool
        Copy adata

    Returns
    -------
    AnnData
        Same spots as adata (X and var_names reflect gene-frequency
        filtering; obs is preserved from the input). obsm['spatial'] holds
        the 2D coordinates. obsp['dot_spatial_pairs'] holds the
        spot-neighbor graph as a symmetric sparse matrix of
        cosine-similarity edge weights, present only if any pairs were
        found. Not named obsp['spatial_connectivities'] deliberately --
        unlike squidpy's slot of that name, these weights come from
        gene-expression similarity within a spatial radius, not from
        spatial distance alone.
    """
    if copy:
        adata = adata.copy()

    if spatial_key not in adata.obsm:
        raise ValueError(f"Spatial coordinates not found in adata.obsm['{spatial_key}']")
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.shape[1] > 2:
        coords = coords[:, :2]
    adata.obsm['spatial'] = coords

    if verbose:
        print(f"Processing spatial data: {adata.shape}")

    _validate_spatial_input(adata, warn_mt=warn_mt)

    # Gene frequency filter
    if th_gene_high < 1 or th_gene_low > 0:
        gene_freq = np.asarray((adata.X > 0).mean(axis=0)).flatten()
        valid = (gene_freq > th_gene_low) & (gene_freq < th_gene_high)
        adata = adata[:, valid].copy()
        if verbose:
            print(f"Filtered to {adata.shape[1]} genes")

    X = adata.X

    # Spatial pairs
    if th_spatial > 0:
        if issparse(X):
            X_norm = sk_normalize(X, norm='l2', axis=1, copy=True)
        else:
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X_norm = X / norms

        if verbose:
            print("Finding spatial neighbours...")

        N = coords.shape[0]
        n_neighbors = 8

        if radius == 'auto':
            nbrs_est = NearestNeighbors(
                n_neighbors=min(n_neighbors + 1, N),
                algorithm='ball_tree',
                metric='euclidean'
            )
            nbrs_est.fit(coords)
            dists, _ = nbrs_est.kneighbors(coords)
            radius = float(np.quantile(dists[:, 1:].ravel(), 0.9) * 1.05)
            if verbose:
                print(f"Estimated spatial radius: {radius:.2f}")

        if verbose:
            print(f"Finding spatial neighbors (radius={radius:.2f})...")

        nbrs = NearestNeighbors(radius=radius, algorithm='ball_tree', metric='euclidean')
        nbrs.fit(coords)
        distances_list, indices_list = nbrs.radius_neighbors(coords)

        all_i = []
        all_j = []
        for i in range(N):
            nbr = indices_list[i]
            mask = nbr > i
            js = nbr[mask]
            if len(js) > 0:
                all_i.append(np.full(len(js), i, dtype=np.int64))
                all_j.append(js.astype(np.int64))

        if len(all_i) > 0:
            i_idx = np.concatenate(all_i)
            j_idx = np.concatenate(all_j)

            # Compute cosine similarities
            PAIR_BATCH = 500_000
            n_pairs = len(i_idx)
            weights = np.empty(n_pairs, dtype=np.float64)

            for start in range(0, n_pairs, PAIR_BATCH):
                end = min(start + PAIR_BATCH, n_pairs)
                bi = i_idx[start:end]
                bj = j_idx[start:end]

                if issparse(X_norm):
                    Xi = X_norm[bi]
                    Xj = X_norm[bj]
                    sims = np.asarray(Xi.multiply(Xj).sum(axis=1)).flatten()
                else:
                    sims = np.einsum('ij,ij->i', X_norm[bi], X_norm[bj])

                weights[start:end] = sims

            # Filter by threshold
            valid = weights >= th_spatial
            i_idx = i_idx[valid]
            j_idx = j_idx[valid]
            weights = weights[valid]

            max_pairs = N

            if len(i_idx) > max_pairs:
                keep = np.argsort(weights)[::-1][:max_pairs]
                i_idx = i_idx[keep]
                j_idx = j_idx[keep]
                weights = weights[keep]
            elif th_nonspatial > 0 and len(i_idx) < max_pairs:
                if issparse(X_norm):
                    sim_full = np.asarray(X_norm @ X_norm.T.toarray()) if hasattr(X_norm, 'toarray') else np.asarray((X_norm @ X_norm.T).todense())
                else:
                    sim_full = X_norm @ X_norm.T

                tri_i, tri_j = np.triu_indices(N, k=1)
                tri_w = sim_full[tri_i, tri_j]
                mask = tri_w >= th_nonspatial
                cand_i = tri_i[mask]
                cand_j = tri_j[mask]
                cand_w = tri_w[mask]

                existing = set(zip(i_idx.tolist(), j_idx.tolist()))
                keep_mask = np.array([
                    (int(a), int(b)) not in existing for a, b in zip(cand_i, cand_j)
                ], dtype=bool)
                cand_i = cand_i[keep_mask]
                cand_j = cand_j[keep_mask]
                cand_w = cand_w[keep_mask]

                slots = max_pairs - len(i_idx)
                if len(cand_i) > slots:
                    top = np.argsort(cand_w)[::-1][:slots]
                    cand_i = cand_i[top]
                    cand_j = cand_j[top]
                    cand_w = cand_w[top]

                i_idx = np.concatenate([i_idx, cand_i.astype(np.int64)])
                j_idx = np.concatenate([j_idx, cand_j.astype(np.int64)])
                weights = np.concatenate([weights, cand_w.astype(np.float64)])

            if len(i_idx) > 0:
                if verbose:
                    print(f"Found {len(i_idx)} spatial pairs")

                adata.obsp['dot_spatial_pairs'] = _symmetric_pairs_matrix(
                    i_idx, j_idx, weights, n=coords.shape[0]
                )
            elif verbose:
                print("No spatial pairs found")
        elif verbose:
            print("No spatial pairs found")

    if verbose:
        print(f"Spatial data prepared: {X.shape[0]} spots, {X.shape[1]} genes")
        if issparse(X):
            print(f"Sparsity: {1 - X.nnz / (X.shape[0] * X.shape[1]):.2%}")

    return adata
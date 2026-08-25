"""Synthetic datasets for testing and examples."""

from typing import Tuple

import numpy as np


def toy_reference(
    n_major_types: int = 2,
    n_subtypes_per_major: int = 3,
    n_cells_per_subtype: int = 50,
    n_genes: int = 100,
    n_major_markers: int = 10,
    n_subtype_markers: int = 5,
    major_effect: float = 20.0,
    subtype_effect: float = 8.0,
    background_range: Tuple[int, int] = (1, 10),
    major_prefix: str = "Major",
    subtype_prefix: str = "Sub",
    name_sep: str = "_",
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic expression data with a known, two-level (major type
    to subtype) marker structure, for testing subtype-discovery code
    against ground truth.

    Parameters
    ----------
    n_major_types : int
        Number of major types to generate.
    n_subtypes_per_major : int
        Number of subtypes within each major type.
    n_cells_per_subtype : int
        Number of cells per subtype (uniform across subtypes).
    n_genes : int
        Total number of genes. Must be large enough to fit every major-type
        and subtype marker block without overlap.
    n_major_markers : int
        Number of marker genes per major type.
    n_subtype_markers : int
        Number of marker genes per subtype.
    major_effect : float
        Amount added to a major type's marker genes, for its own cells.
    subtype_effect : float
        Amount added to a subtype's marker genes, for its own cells.
    background_range : tuple of int
        (low, high) bounds of the background noise, before any marker
        effect is added. low is inclusive, high is exclusive, matching
        numpy's Generator.integers. low must be < high.
    major_prefix : str
        Prefix for major type names, e.g. "Major" -> "Major0".
    subtype_prefix : str
        Prefix for the subtype part of a subtype name, e.g. "Sub" ->
        "Major0_Sub1".
    name_sep : str
        Separator between a major type name and its subtype prefix.
        name_sep and subtype_prefix cannot both be empty.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_cells, n_genes)
        Synthetic expression matrix. Each major type has its own block of
        marker genes elevated for all its cells. Within each major type,
        each subtype has its own, smaller block of marker genes elevated
        only for its own cells. Everywhere else is uniform background
        noise.
    major_types : np.ndarray, shape (n_cells,)
        Major type label for each cell.
    subtypes : np.ndarray, shape (n_cells,)
        Ground-truth subtype label for each cell. Names are unique across
        major types, e.g. "Major0_Sub1". This makes the output usable both
        as ground truth for validating discovered subtypes and as a
        predefined subtype annotation in its own right.
    """
    n_major_marker_genes = n_major_types * n_major_markers
    n_subtype_marker_genes = n_major_types * n_subtypes_per_major * n_subtype_markers
    if n_major_marker_genes + n_subtype_marker_genes > n_genes:
        raise ValueError(
            f"n_genes={n_genes} too small, need "
            f">= {n_major_marker_genes + n_subtype_marker_genes}."
        )

    for param_name, value in [
        ("major_prefix", major_prefix), ("subtype_prefix", subtype_prefix), ("name_sep", name_sep)
    ]:
        if not isinstance(value, str):
            raise TypeError(f"{param_name} must be a str, got {type(value).__name__}.")

    if name_sep == "" and subtype_prefix == "":
        raise ValueError("name_sep and subtype_prefix cannot both be empty.")

    if len(background_range) != 2:
        raise ValueError(f"background_range must have 2 values, got {len(background_range)}.")
    background_low, background_high = background_range
    if background_low >= background_high:
        raise ValueError(f"background_range low ({background_low}) must be < high ({background_high}).")

    rng = np.random.default_rng(random_state)

    n_cells = n_major_types * n_subtypes_per_major * n_cells_per_subtype
    X = rng.integers(background_low, background_high, size=(n_cells, n_genes)).astype(np.float64)
    major_types = np.empty(n_cells, dtype=object)
    subtypes = np.empty(n_cells, dtype=object)

    next_marker_gene = 0
    row = 0
    for m in range(n_major_types):
        major_name = f"{major_prefix}{m}"
        major_genes = slice(next_marker_gene, next_marker_gene + n_major_markers)
        next_marker_gene += n_major_markers

        for s in range(n_subtypes_per_major):
            subtype_name = f"{major_name}{name_sep}{subtype_prefix}{s}"
            subtype_genes = slice(next_marker_gene, next_marker_gene + n_subtype_markers)
            next_marker_gene += n_subtype_markers

            block = slice(row, row + n_cells_per_subtype)
            X[block, major_genes] += major_effect
            X[block, subtype_genes] += subtype_effect
            major_types[block] = major_name
            subtypes[block] = subtype_name
            row += n_cells_per_subtype

    return X, major_types, subtypes

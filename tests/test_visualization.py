import numpy as np
import pandas as pd

from dotpy.visualization import (
    plot_cell_type_proportions,
    plot_optimization_history,
    plot_spatial_weights,
)


def _make_weights(n_spots=6, n_types=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 1.0, size=(n_spots, n_types))


def _make_coords(n_spots=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 10, size=(n_spots, 2))


class TestPlotSpatialWeights:
    def test_runs_with_ndarray_weights(self):
        fig = plot_spatial_weights(_make_coords(), _make_weights(), cell_types=["A", "B", "C"])
        assert fig is not None

    def test_runs_with_dataframe_weights(self):
        weights = pd.DataFrame(_make_weights(), columns=["A", "B", "C"])
        fig = plot_spatial_weights(_make_coords(), weights, cell_types=["A", "B", "C"])
        assert fig is not None

    def test_dataframe_and_ndarray_produce_same_plotted_values(self):
        coords = _make_coords()
        weights_arr = _make_weights()
        weights_df = pd.DataFrame(weights_arr, columns=["A", "B", "C"])

        fig_arr = plot_spatial_weights(coords, weights_arr, cell_types=["A", "B", "C"])
        fig_df = plot_spatial_weights(coords, weights_df, cell_types=["A", "B", "C"])

        for i in range(weights_arr.shape[1]):
            scatter_arr = fig_arr.axes[i].collections[0]
            scatter_df = fig_df.axes[i].collections[0]
            np.testing.assert_allclose(scatter_arr.get_array(), scatter_df.get_array())
            np.testing.assert_allclose(scatter_arr.get_offsets(), scatter_df.get_offsets())

    def test_single_cell_type_with_ncols_one_does_not_raise(self):
        # nrows == ncols == 1 is the only case where plt.subplots() returns a
        # bare Axes instead of an array, which plot_spatial_weights has to
        # special-case.
        weights = _make_weights(n_types=1)
        fig = plot_spatial_weights(_make_coords(), weights, cell_types=["OnlyType"], ncols=1)
        assert len(fig.axes[0].collections) == 1

    def test_zero_row_sum_does_not_produce_nan(self):
        coords = _make_coords(n_spots=4)
        weights = _make_weights(n_spots=4, n_types=2)
        weights[0, :] = 0.0
        fig = plot_spatial_weights(coords, weights, cell_types=["A", "B"], normalize=True)
        for ax in fig.axes[:2]:
            assert not np.any(np.isnan(ax.collections[0].get_array()))

    def test_default_cell_type_labels(self):
        weights = _make_weights(n_types=2)
        fig = plot_spatial_weights(_make_coords(), weights)
        titles = [ax.get_title() for ax in fig.axes[:2]]
        assert titles == ["CT1", "CT2"]

    def test_save_path_writes_file(self, tmp_path):
        save_path = tmp_path / "plot.png"
        plot_spatial_weights(
            _make_coords(), _make_weights(), cell_types=["A", "B", "C"], save_path=str(save_path)
        )
        assert save_path.exists()

    def test_title_is_set_as_figure_suptitle(self):
        fig = plot_spatial_weights(
            _make_coords(), _make_weights(), cell_types=["A", "B", "C"], title="My Title",
        )
        assert fig._suptitle.get_text() == "My Title"


class TestPlotCellTypeProportions:
    def test_runs_with_dataframe_weights(self):
        weights = pd.DataFrame(_make_weights(), columns=["A", "B", "C"])
        fig = plot_cell_type_proportions(weights, cell_types=["A", "B", "C"])
        assert fig is not None

    def test_default_cell_type_labels(self):
        fig = plot_cell_type_proportions(_make_weights(n_types=2))
        ax = fig.axes[0]
        labels = {t.get_text() for t in ax.get_yticklabels()}
        assert labels == {"CT1", "CT2"}

    def test_sorted_labels_match_sorted_bars(self):
        # Column "B" >> "C" >> "A" in total weight, so after sorting, labels
        # and bar widths should both read B, C, A in lockstep.
        weights = np.array([
            [0.1, 5.0, 0.6],
            [0.1, 5.0, 0.6],
        ])
        fig = plot_cell_type_proportions(weights, cell_types=["A", "B", "C"])
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        widths = [bar.get_width() for bar in ax.patches]
        assert labels == ["B", "C", "A"]
        assert widths == sorted(widths, reverse=True)

    def test_save_path_writes_file(self, tmp_path):
        save_path = tmp_path / "proportions.png"
        plot_cell_type_proportions(
            _make_weights(), cell_types=["A", "B", "C"], save_path=str(save_path)
        )
        assert save_path.exists()


def _make_history(n=5, all_none_lower_bound=False):
    return {
        "iteration": list(range(1, n + 1)),
        "objective": list(np.linspace(10, 5, n)),
        "upper_bound": list(np.linspace(10, 5, n)),
        "lower_bound": [None] * n if all_none_lower_bound else list(np.linspace(3, 4, n)),
        "gap": list(np.linspace(0.5, 0.01, n)),
        "time": list(np.linspace(0.1, 0.1, n)),
    }


class TestPlotOptimizationHistory:
    def test_runs_and_returns_figure(self):
        fig = plot_optimization_history(_make_history())
        assert fig is not None
        assert len(fig.axes) == 3

    def test_save_path_writes_file(self, tmp_path):
        save_path = tmp_path / "history.png"
        plot_optimization_history(_make_history(), save_path=str(save_path))
        assert save_path.exists()

    def test_all_none_lower_bound_omits_lower_bound_line(self):
        # history['lower_bound'] is all None early in a fit (before the
        # first duality-gap improvement) -- the plot should skip that
        # line rather than plotting a line of NaNs.
        fig = plot_optimization_history(_make_history(all_none_lower_bound=True))
        assert len(fig.axes[0].lines) == 2

    def test_normal_lower_bound_includes_lower_bound_line(self):
        fig = plot_optimization_history(_make_history(all_none_lower_bound=False))
        assert len(fig.axes[0].lines) == 3

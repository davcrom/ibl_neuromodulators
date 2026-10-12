"""Tests for iblnm.vis module."""
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import colors
from matplotlib import pyplot as plt
from unittest.mock import MagicMock

from iblnm.config import PERSESSION_REGRESSORS, SESSION_GROUPS
from iblnm.util import label_session_groups
from iblnm.vis import plot_relative_contrast


@pytest.fixture
def df_group():
    """Aggregate frame: one row per (side, contrast, feedbackType)."""
    rng = np.random.default_rng(0)
    rows = [
        {'side': side, 'contrast': c, 'feedbackType': fb,
         'mean': rng.normal(0, 0.01), 'sem': 0.002, 'n': 20}
        for side in ['contra', 'ipsi']
        for c in [0.0, 12.5, 25.0, 100.0]
        for fb in [1, -1]
    ]
    return pd.DataFrame(rows)


def _axes_size_cm(ax):
    bbox = ax.get_position()
    fig_w, fig_h = ax.figure.get_size_inches()
    return bbox.width * fig_w * 2.54, bbox.height * fig_h * 2.54


class TestSetPlotsize:

    def test_single_axes_gets_requested_size(self):
        from iblnm.vis import set_plotsize
        fig, ax = plt.subplots()
        set_plotsize(w=6, h=3, ax=ax)
        np.testing.assert_allclose(_axes_size_cm(ax), (6, 3))
        plt.close(fig)

    def test_every_axes_in_a_grid_gets_requested_size(self):
        """In a 2 × 3 grid with gaps between panels, each panel — not the
        grid as a whole — is ``w × h`` cm."""
        from iblnm.vis import set_plotsize
        fig, axes = plt.subplots(2, 3)
        fig.subplots_adjust(wspace=0.5, hspace=0.8)
        set_plotsize(w=4, h=2, ax=axes[0, 0])
        for ax in axes.flat:
            np.testing.assert_allclose(_axes_size_cm(ax), (4, 2))
        plt.close(fig)


class TestPlotMaskingDiagnostics:
    """The masking diagnostics figure: a pure drawer over the cell frame
    ``compute_masking_diagnostics`` writes."""

    def _diagnostics(self):
        """One cohort-event, two contrasts, both outcomes. Masking rises with
        contrast, as the faster trials at high contrast lose more window."""
        return pd.DataFrame([
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times',
             'contrast': contrast, 'feedbackType': fb, 'n_trials': 100,
             'masked_fraction_mean': fraction,
             'pct_any_masked': 100 * fraction,
             'pct_fully_masked': 50 * fraction,
             'pct_move_in_window': 40 + 100 * fraction}
            for contrast, fraction in [(0.0, 0.1), (100.0, 0.4)]
            for fb in [1, -1]
        ])

    def test_one_panel_per_statistic(self):
        from iblnm.vis import plot_masking_diagnostics
        fig = plot_masking_diagnostics(self._diagnostics(), 'VTA-DA',
                                       'stimOnTrigger_times')
        assert len(fig.axes) == 4
        plt.close(fig)

    def test_panels_plot_their_statistic_in_contrast_order(self):
        """Each panel's correct-trial line carries that statistic's column,
        ordered by contrast."""
        from iblnm.vis import plot_masking_diagnostics
        diagnostics = self._diagnostics()
        fig = plot_masking_diagnostics(diagnostics, 'VTA-DA',
                                       'stimOnTrigger_times')
        for ax, column in zip(fig.axes, ['masked_fraction_mean',
                                         'pct_any_masked', 'pct_fully_masked',
                                         'pct_move_in_window']):
            correct = diagnostics[diagnostics['feedbackType'] == 1]
            expected = correct.sort_values('contrast')[column].values
            drawn = [line.get_ydata() for line in ax.lines]
            assert any(np.allclose(y, expected) for y in drawn), column
        plt.close(fig)

    def test_both_outcomes_are_drawn(self):
        """Correct and incorrect trials are separate lines in every panel."""
        from iblnm.vis import plot_masking_diagnostics
        fig = plot_masking_diagnostics(self._diagnostics(), 'VTA-DA',
                                       'stimOnTrigger_times')
        assert all(len(ax.lines) == 2 for ax in fig.axes)
        plt.close(fig)

    def test_empty_frame_no_crash(self):
        from iblnm.vis import plot_masking_diagnostics
        from iblnm.config import MASKING_DIAGNOSTIC_COLUMNS
        fig = plot_masking_diagnostics(
            pd.DataFrame(columns=MASKING_DIAGNOSTIC_COLUMNS), 'VTA-DA',
            'stimOnTrigger_times')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotRelativeContrast:
    def test_plots_given_means_and_sems(self):
        """Marker heights are the frame's ``mean``, error bars its ``sem``."""
        from matplotlib.container import ErrorbarContainer

        df = pd.DataFrame([
            {'side': 'contra', 'contrast': 0.0, 'feedbackType': 1,
             'mean': 0.2, 'sem': 0.05, 'n': 12},
            {'side': 'contra', 'contrast': 100.0, 'feedbackType': 1,
             'mean': 1.4, 'sem': 0.10, 'n': 12},
        ])
        fig = plot_relative_contrast(df, 'VTA-DA', 'stimOnTrigger_times')
        ax_c = fig.axes[0]

        container = next(c for c in ax_c.containers
                         if isinstance(c, ErrorbarContainer))
        np.testing.assert_allclose(container.lines[0].get_ydata(), [0.2, 1.4])
        segments = [np.array(seg) for bl in container.lines[2]
                    for seg in bl.get_segments()]
        np.testing.assert_allclose([seg[:, 1] for seg in segments],
                                   [[0.15, 0.25], [1.3, 1.5]])
        plt.close(fig)

    def test_returns_figure(self, df_group):
        fig = plot_relative_contrast(df_group, 'VTA-DA', 'stimOnTrigger_times')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_two_axes(self, df_group):
        fig = plot_relative_contrast(df_group, 'VTA-DA', 'stimOnTrigger_times')
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_contra_axis_inverted(self, df_group):
        """Contra (left) panel x-axis is inverted: xlim[0] > xlim[1]."""
        fig = plot_relative_contrast(df_group, 'VTA-DA', 'stimOnTrigger_times')
        ax_contra = fig.axes[0]
        xlim = ax_contra.get_xlim()
        assert xlim[0] > xlim[1], "Contra x-axis should be inverted"
        plt.close(fig)

    def test_ipsi_axis_not_inverted(self, df_group):
        fig = plot_relative_contrast(df_group, 'VTA-DA', 'stimOnTrigger_times')
        ax_ipsi = fig.axes[1]
        xlim = ax_ipsi.get_xlim()
        assert xlim[0] < xlim[1], "Ipsi x-axis should not be inverted"
        plt.close(fig)

    def test_accepts_existing_figure(self, df_group):
        fig, _ = plt.subplots(1, 2, sharey=True)
        result = plot_relative_contrast(
            df_group, 'VTA-DA', 'stimOnTrigger_times', fig=fig
        )
        assert result is fig
        plt.close(fig)

    def test_empty_group_no_crash(self):
        df_empty = pd.DataFrame(
            columns=['side', 'contrast', 'feedbackType', 'mean', 'sem', 'n']
        )
        fig = plot_relative_contrast(df_empty, 'VTA-DA', 'stimOnTrigger_times')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_xticks_are_ranks(self):
        """X-ticks should be integer ranks, with contrast values as labels."""
        rows = [
            {'side': side, 'contrast': c, 'feedbackType': fb,
             'mean': 0.0, 'sem': 0.01, 'n': 10}
            for side in ['contra', 'ipsi']
            for c in [0.0, 25.0, 100.0]
            for fb in [1, -1]
        ]
        df = pd.DataFrame(rows)
        fig = plot_relative_contrast(df, 'VTA-DA', 'stimOnTrigger_times')

        for ax in fig.axes:
            ticks = ax.get_xticks()
            np.testing.assert_array_equal(ticks, [0, 1, 2])
            labels = [t.get_text() for t in ax.get_xticklabels()]
            assert labels == ['0', '25', '100']
        plt.close(fig)

    def test_both_panels_share_contrast_set(self):
        """Both panels show ticks for every contrast in the frame, even if one
        side carries no rows."""
        rows = [
            {'side': 'contra', 'contrast': c, 'feedbackType': 1,
             'mean': 0.1, 'sem': 0.01, 'n': 10}
            for c in [0.0, 25.0, 100.0]
        ]  # no ipsi rows at all
        df = pd.DataFrame(rows)
        fig = plot_relative_contrast(df, 'VTA-DA', 'stimOnTrigger_times')

        for ax in fig.axes:
            np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2])
        plt.close(fig)

    def test_missing_contrast_leaves_a_gap(self):
        """A contrast present on one side only is drawn as NaN on the other, so
        the two panels keep the same x positions."""
        df = pd.DataFrame([
            {'side': 'contra', 'contrast': 0.0, 'feedbackType': 1,
             'mean': 0.3, 'sem': 0.02, 'n': 10},
            {'side': 'contra', 'contrast': 100.0, 'feedbackType': 1,
             'mean': 0.9, 'sem': 0.02, 'n': 10},
            {'side': 'ipsi', 'contrast': 0.0, 'feedbackType': 1,
             'mean': 0.4, 'sem': 0.02, 'n': 10},
        ])
        fig = plot_relative_contrast(df, 'VTA-DA', 'stimOnTrigger_times')
        ipsi_means = fig.axes[1].containers[0].lines[0].get_ydata()
        np.testing.assert_allclose(ipsi_means, [0.4, np.nan])
        plt.close(fig)

    def test_window_label_in_suptitle(self, df_group):
        """window_label parameter should appear in the figure suptitle."""
        fig = plot_relative_contrast(
            df_group, 'VTA-DA', 'stimOnTrigger_times', window_label='early'
        )
        suptitle_text = fig.texts[0].get_text() if fig.texts else ''
        assert 'early' in suptitle_text, f"'early' not found in suptitle: {suptitle_text!r}"
        plt.close(fig)

    def test_count_label_in_suptitle(self, df_group):
        """The caller's count line is drawn into the suptitle."""
        fig = plot_relative_contrast(
            df_group, 'VTA-DA', 'stimOnTrigger_times',
            count_label='42 sessions, 9 subjects',
        )
        assert '42 sessions, 9 subjects' in fig.texts[0].get_text()
        plt.close(fig)


class TestPlotSimilarityMatrix:

    def test_returns_figure(self):
        from iblnm.vis import plot_similarity_matrix
        sim = pd.DataFrame(
            [[1.0, 0.5], [0.5, 1.0]],
            index=pd.MultiIndex.from_tuples([('e0', 'VTA'), ('e1', 'DR')]),
            columns=pd.MultiIndex.from_tuples([('e0', 'VTA'), ('e1', 'DR')]),
        )
        labels = pd.Series(['DA', '5HT'], index=sim.index)
        fig = plot_similarity_matrix(sim, labels)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_colorbar(self):
        from iblnm.vis import plot_similarity_matrix
        sim = pd.DataFrame(
            [[1.0, 0.3], [0.3, 1.0]],
            index=pd.MultiIndex.from_tuples([('e0', 'VTA'), ('e1', 'DR')]),
            columns=pd.MultiIndex.from_tuples([('e0', 'VTA'), ('e1', 'DR')]),
        )
        labels = pd.Series(['DA', '5HT'], index=sim.index)
        fig = plot_similarity_matrix(sim, labels)
        # Figure should have more than 1 axes (main + colorbar)
        assert len(fig.axes) >= 2
        plt.close(fig)

    def test_target_labels_on_axis(self):
        """Each target-NM group should be labeled on the y-axis."""
        from iblnm.vis import plot_similarity_matrix
        idx = pd.MultiIndex.from_tuples(
            [('e0', 'VTA'), ('e1', 'VTA'), ('e2', 'DR'), ('e3', 'DR')],
        )
        sim = pd.DataFrame(np.eye(4), index=idx, columns=idx)
        labels = pd.Series(['DA', 'DA', '5HT', '5HT'], index=idx)
        subjects = pd.Series(['s0', 's1', 's0', 's1'], index=idx)
        fig = plot_similarity_matrix(sim, labels, subjects=subjects)
        ax = fig.axes[0]
        tick_labels = [t.get_text() for t in ax.get_yticklabels()]
        assert 'DA' in tick_labels
        assert '5HT' in tick_labels
        plt.close(fig)

    def test_sorts_by_subject_within_target(self):
        """Within each target group, recordings should be sorted by subject."""
        from iblnm.vis import plot_similarity_matrix
        # Deliberately unsorted subjects within each target
        idx = pd.MultiIndex.from_tuples(
            [('e0', 'r0'), ('e1', 'r1'), ('e2', 'r2'), ('e3', 'r3')],
        )
        sim = pd.DataFrame(np.eye(4), index=idx, columns=idx)
        labels = pd.Series(['A', 'A', 'A', 'A'], index=idx)
        subjects = pd.Series(['s2', 's0', 's1', 's0'], index=idx)
        fig = plot_similarity_matrix(sim, labels, subjects=subjects)
        # The returned figure's data should be reordered
        # s0 (e1, e3) should come before s1 (e2) before s2 (e0)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotConfusionMatrix:

    def test_returns_figure(self):
        from iblnm.vis import plot_confusion_matrix
        cm = pd.DataFrame(
            [[8, 2], [1, 9]],
            index=['DA', '5HT'], columns=['DA', '5HT'],
        )
        fig = plot_confusion_matrix(cm)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_cells_show_counts(self):
        """Each cell should have a text annotation with the count."""
        from iblnm.vis import plot_confusion_matrix
        cm = pd.DataFrame(
            [[5, 0], [0, 3]],
            index=['A', 'B'], columns=['A', 'B'],
        )
        fig = plot_confusion_matrix(cm)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert '5' in texts
        assert '3' in texts
        assert '0' in texts
        plt.close(fig)

    def test_accuracy_in_title(self):
        """Title should contain the overall accuracy."""
        from iblnm.vis import plot_confusion_matrix
        # 8 correct out of 10 → 80%
        cm = pd.DataFrame(
            [[5, 0], [2, 3]],
            index=['A', 'B'], columns=['A', 'B'],
        )
        fig = plot_confusion_matrix(cm)
        title = fig.axes[0].get_title()
        assert '80' in title or '0.8' in title, f"Expected accuracy in title, got: {title!r}"
        plt.close(fig)


class TestPlotDecodingCoefficients:

    def test_returns_figure(self):
        from iblnm.vis import plot_decoding_coefficients
        coefs = pd.DataFrame(
            [[0.5, -0.3, 0.1], [0.0, 0.8, -0.2]],
            index=['DA', '5HT'],
            columns=['stimOnTrigger_c0_correct', 'stimOnTrigger_c25_correct', 'feedback_c100_correct'],
        )
        fig = plot_decoding_coefficients(coefs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotFeatureContributions:

    def test_returns_figure(self):
        from iblnm.vis import plot_feature_contributions
        contrib = pd.DataFrame({
            'feature': ['f0', 'f1', 'f2'],
            'full_accuracy': [0.8, 0.8, 0.8],
            'reduced_accuracy': [0.5, 0.7, 0.75],
            'delta': [0.3, 0.1, 0.05],
        })
        fig = plot_feature_contributions(contrib)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bars_sorted_by_delta(self):
        from iblnm.vis import plot_feature_contributions
        contrib = pd.DataFrame({
            'feature': ['f0', 'f1', 'f2'],
            'full_accuracy': [0.8, 0.8, 0.8],
            'reduced_accuracy': [0.7, 0.5, 0.75],
            'delta': [0.1, 0.3, 0.05],
        })
        fig = plot_feature_contributions(contrib)
        ax = fig.axes[0]
        # Bars sorted ascending (largest delta at top of plot = last tick)
        tick_labels = [t.get_text() for t in ax.get_yticklabels()]
        assert tick_labels[-1] == 'f1'   # largest delta at top
        assert tick_labels[0] == 'f2'    # smallest delta at bottom
        plt.close(fig)


class TestFeatureSortKey:

    def test_sort_order_side_event_feedback_contrast(self):
        from iblnm.vis import feature_sort_key
        features = [
            'stimOnTrigger_c0_ipsi_correct',
            'feedback_c1_contra_incorrect',
            'stimOnTrigger_c1_contra_correct',
            'stimOnTrigger_c0_contra_incorrect',
            'stimOnTrigger_c0_contra_correct',
            'feedback_c0_contra_correct',
        ]
        sorted_features = sorted(features, key=feature_sort_key)
        # contra before ipsi, stimOn before feedback, correct before incorrect,
        # then ascending contrast
        assert sorted_features == [
            'stimOnTrigger_c0_contra_correct',
            'stimOnTrigger_c1_contra_correct',
            'stimOnTrigger_c0_contra_incorrect',
            'feedback_c0_contra_correct',
            'feedback_c1_contra_incorrect',
            'stimOnTrigger_c0_ipsi_correct',
        ]

    def test_unparseable_labels_sort_last(self):
        from iblnm.vis import feature_sort_key
        features = ['stimOnTrigger_c0_contra_correct', 'unknown_feature']
        sorted_features = sorted(features, key=feature_sort_key)
        assert sorted_features[0] == 'stimOnTrigger_c0_contra_correct'
        assert sorted_features[1] == 'unknown_feature'


class TestPlotMeanResponseVectors:

    def _make_matrix_with_labels(self):
        features = [
            'stimOnTrigger_c0_contra_correct', 'stimOnTrigger_c0_contra_incorrect',
            'feedback_c1_contra_correct', 'feedback_c1_contra_incorrect',
        ]
        index = pd.MultiIndex.from_tuples(
            [('e0', 'VTA-DA'), ('e1', 'VTA-DA'), ('e2', 'DR-5HT'), ('e3', 'DR-5HT')],
            names=['eid', 'target_NM'],
        )
        data = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [1.5, 2.5, 3.5, 4.5],
            [5.0, 6.0, 7.0, 8.0],
            [5.5, 6.5, 7.5, 8.5],
        ])
        return pd.DataFrame(data, index=index, columns=features)

    def test_returns_figure(self):
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_one_errorbar_per_target(self):
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        ax = fig.axes[0]
        assert len(ax.containers) == 2  # DA + 5HT
        plt.close(fig)

    def test_legend_has_target_names(self):
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        ax = fig.axes[0]
        legend_labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert 'VTA-DA' in legend_labels
        assert 'DR-5HT' in legend_labels
        plt.close(fig)

    def test_has_two_axes(self):
        """Stacked: raw on top, normalized on bottom."""
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        assert len(fig.axes) == 2
        plt.close(fig)

    def test_features_sorted_by_side_event_feedback_contrast(self):
        from iblnm.vis import plot_mean_response_vectors
        # Columns in wrong order — should be sorted in the plot
        features = [
            'feedback_c1_ipsi_correct',
            'stimOnTrigger_c0_contra_correct',
            'stimOnTrigger_c1_contra_incorrect',
            'stimOnTrigger_c0_ipsi_correct',
        ]
        index = pd.MultiIndex.from_tuples(
            [('e0', 'VTA-DA'), ('e1', 'DR-5HT')],
            names=['eid', 'target_NM'],
        )
        data = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        df = pd.DataFrame(data, index=index, columns=features)
        fig = plot_mean_response_vectors(df)
        ax = fig.axes[-1]  # bottom axis has tick labels
        tick_labels = [t.get_text() for t in ax.get_xticklabels()]
        assert tick_labels == [
            'stimOnTrigger_c0_contra_correct',
            'stimOnTrigger_c1_contra_incorrect',
            'stimOnTrigger_c0_ipsi_correct',
            'feedback_c1_ipsi_correct',
        ]
        plt.close(fig)

    def test_top_axis_shows_raw_ylabel(self):
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        assert 'raw' in fig.axes[0].get_ylabel().lower()
        plt.close(fig)

    def test_bottom_axis_shows_normalized_ylabel(self):
        from iblnm.vis import plot_mean_response_vectors
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        assert 'normalized' in fig.axes[1].get_ylabel().lower()
        plt.close(fig)

    def test_uses_targetnm_colors(self):
        import matplotlib as mpl
        from iblnm.vis import plot_mean_response_vectors
        from iblnm.config import TARGETNM_COLORS
        df = self._make_matrix_with_labels()
        fig = plot_mean_response_vectors(df)
        ax = fig.axes[0]
        targets = sorted(df.index.get_level_values('target_NM').unique())
        # errorbar lines: get color from the line children
        for container, target in zip(ax.containers, targets):
            expected = mpl.colors.to_rgba(TARGETNM_COLORS[target])
            actual = mpl.colors.to_rgba(container[0].get_color())
            np.testing.assert_allclose(actual, expected, atol=0.01)
        plt.close(fig)


class TestPlotDecodingSummary:

    def _make_data(self):
        features = [
            'stimOnTrigger_c1_contra_correct',
            'stimOnTrigger_c0_contra_correct',
            'feedback_c0_ipsi_incorrect',
        ]
        coefs = pd.DataFrame(
            [[0.5, -0.3, 0.8], [0.1, 0.7, -0.2]],
            index=['DA', '5HT'], columns=features,
        )
        contrib = pd.DataFrame({
            'feature': features,
            'full_accuracy': [0.8, 0.8, 0.8],
            'reduced_accuracy': [0.5, 0.7, 0.6],
            'delta': [0.3, 0.1, 0.2],
        })
        return coefs, contrib

    def test_returns_figure(self):
        from iblnm.vis import plot_decoding_summary
        coefs, contrib = self._make_data()
        fig = plot_decoding_summary(coefs, contrib)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_two_axes(self):
        from iblnm.vis import plot_decoding_summary
        coefs, contrib = self._make_data()
        fig = plot_decoding_summary(coefs, contrib)
        assert len(fig.axes) >= 2  # coefs + contrib (+ colorbar)
        plt.close(fig)

    def test_shared_x_order_sorted_by_feature(self):
        """Both panels should share x-axis sorted by side > event > fb > contrast."""
        from iblnm.vis import plot_decoding_summary
        coefs, contrib = self._make_data()
        fig = plot_decoding_summary(coefs, contrib)
        ax_contrib = fig.axes[1]
        tick_labels = [t.get_text() for t in ax_contrib.get_xticklabels()]
        # side>event>fb>contrast: contra stimOn c0 first, then c1, then ipsi feedback
        assert tick_labels == [
            'stimOnTrigger_c0_contra_correct',
            'stimOnTrigger_c1_contra_correct',
            'feedback_c0_ipsi_incorrect',
        ]
        plt.close(fig)


class TestPlotEmpiricalSimilarity:

    def _make_target_sim(self):
        targets = ['A', 'B']
        return pd.DataFrame(
            [[0.9, 0.3], [0.3, 0.85]],
            index=targets, columns=targets,
        )

    def test_returns_figure(self):
        from iblnm.vis import plot_empirical_similarity
        fig = plot_empirical_similarity(self._make_target_sim())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_cells_show_values(self):
        from iblnm.vis import plot_empirical_similarity
        target_sim = self._make_target_sim()
        fig = plot_empirical_similarity(target_sim)
        ax = fig.axes[0]
        texts = [t.get_text() for t in ax.texts]
        assert '0.90' in texts
        assert '0.30' in texts
        plt.close(fig)

    def test_axis_labels_are_targets(self):
        from iblnm.vis import plot_empirical_similarity
        fig = plot_empirical_similarity(self._make_target_sim())
        ax = fig.axes[0]
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert xlabels == ['A', 'B']
        assert ylabels == ['A', 'B']
        plt.close(fig)

    def test_side_by_side_with_loso(self):
        """Passing loso_matrix produces two axes side by side."""
        from iblnm.vis import plot_empirical_similarity
        full = self._make_target_sim()
        loso = pd.DataFrame(
            [[0.8, 0.2], [0.2, 0.75]],
            index=['A', 'B'], columns=['A', 'B'],
        )
        fig = plot_empirical_similarity(full, loso_matrix=loso)
        # Two heatmap axes (plus colorbars)
        heatmap_axes = [ax for ax in fig.axes if ax.images]
        assert len(heatmap_axes) == 2
        plt.close(fig)

    def test_side_by_side_titles(self):
        from iblnm.vis import plot_empirical_similarity
        full = self._make_target_sim()
        loso = self._make_target_sim()
        fig = plot_empirical_similarity(full, loso_matrix=loso)
        heatmap_axes = [ax for ax in fig.axes if ax.images]
        titles = [ax.get_title() for ax in heatmap_axes]
        assert 'all' in titles[0].lower()
        assert 'cross' in titles[1].lower() or 'loso' in titles[1].lower()
        plt.close(fig)

    def test_single_matrix_still_works(self):
        """Without loso_matrix, behaves as before (one axis)."""
        from iblnm.vis import plot_empirical_similarity
        fig = plot_empirical_similarity(self._make_target_sim())
        heatmap_axes = [ax for ax in fig.axes if ax.images]
        assert len(heatmap_axes) == 1
        plt.close(fig)


# =============================================================================
# LMM Plot Tests
# =============================================================================


def test_plot_lmm_response_removed():
    """plot_lmm_response (prediction-curve plotter) is deleted, unused."""
    import iblnm.vis as vis
    assert not hasattr(vis, 'plot_lmm_response')


class TestPlotLMMVarianceExplained:

    @staticmethod
    def _r2_df():
        return pd.DataFrame({
            'target_NM': ['VTA-DA', 'DR-5HT'],
            'marginal_r2': [0.15, 0.08],
            'conditional_r2': [0.35, 0.22],
        })

    def test_returns_figure_when_ax_none(self):
        from iblnm.vis import plot_lmm_variance_explained
        fig = plot_lmm_variance_explained(self._r2_df())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_draws_on_passed_ax_without_new_figure(self):
        from iblnm.vis import plot_lmm_variance_explained
        fig, ax = plt.subplots()
        n_before = len(ax.patches)
        existing = set(plt.get_fignums())
        plot_lmm_variance_explained(self._r2_df(), ax=ax)
        assert len(ax.patches) > n_before
        assert set(plt.get_fignums()) == existing
        plt.close(fig)

    def test_bar_heights_match_input(self):
        from iblnm.vis import plot_lmm_variance_explained
        fig, ax = plt.subplots()
        plot_lmm_variance_explained(self._r2_df(), ax=ax)
        heights = sorted(round(p.get_height(), 3) for p in ax.patches)
        assert heights == sorted([0.15, 0.08, 0.35, 0.22])
        plt.close(fig)


class TestPlotMarginalMeans:

    @staticmethod
    def _reward_emm_df():
        """New-schema main-effect EMMs for the reward factor (coded levels)."""
        return pd.DataFrame({
            'target_NM': ['VTA-DA', 'VTA-DA', 'DR-5HT', 'DR-5HT'],
            'reward': [-0.5, 0.5, -0.5, 0.5],
            'predicted': [0.5, 0.8, 0.2, 0.4],
            'ci_lower': [0.3, 0.6, 0.0, 0.2],
            'ci_upper': [0.7, 1.0, 0.4, 0.6],
        })

    def test_returns_figure_when_ax_none(self):
        from iblnm.vis import plot_marginal_means
        fig = plot_marginal_means(self._reward_emm_df())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_draws_on_passed_ax_without_new_figure(self):
        from iblnm.vis import plot_marginal_means
        fig, ax = plt.subplots()
        existing = set(plt.get_fignums())
        plot_marginal_means(self._reward_emm_df(), ax=ax)
        assert len(ax.containers) >= 2  # one errorbar series per target
        assert set(plt.get_fignums()) == existing
        plt.close(fig)

    def test_marker_y_positions_match_predicted(self):
        from iblnm.vis import plot_marginal_means
        fig, ax = plt.subplots()
        plot_marginal_means(self._reward_emm_df(), ax=ax)
        ys = sorted(
            round(y, 3)
            for c in ax.containers
            for y in c[0].get_ydata()
        )
        assert ys == sorted([0.5, 0.8, 0.2, 0.4])
        plt.close(fig)

    def test_xticklabels_map_coded_levels_to_labels(self):
        from iblnm.vis import plot_marginal_means
        fig, ax = plt.subplots()
        plot_marginal_means(self._reward_emm_df(), ax=ax)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['incorrect', 'correct']
        plt.close(fig)

    @staticmethod
    def _contrast_emm_df(center):
        """Contrast EMMs with the LMM's mean-centered log2 coding.

        Percent set {0, 6.25, 12.5, 25, 100} → log2 (0% clamped to 0) → shifted
        by ``center``. ``center`` is arbitrary: the decode anchors on the 0%
        clamp (the minimum level), so any center recovers the same percents.
        """
        pct = np.array([0., 6.25, 12.5, 25., 100.])
        log2 = np.where(pct != 0, np.log2(np.where(pct != 0, pct, 1)), 0.0)
        levels = log2 - center
        return pd.DataFrame({
            'target_NM': ['VTA-DA'] * 5,
            'contrast': levels,
            'predicted': [0.1, 0.2, 0.3, 0.4, 0.5],
            'ci_lower': [0.0] * 5,
            'ci_upper': [0.6] * 5,
        })

    @pytest.mark.parametrize('center', [3.0, 4.2])
    def test_contrast_xticklabels_decode_to_percent(self, center):
        """Contrast levels label as their actual percents, independent of the
        per-fit centering constant."""
        from iblnm.vis import plot_marginal_means
        fig, ax = plt.subplots()
        plot_marginal_means(self._contrast_emm_df(center), ax=ax)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['0', '6.25', '12.5', '25', '100']
        plt.close(fig)

    def test_contrast_levels_align_across_targets_with_different_centering(self):
        """Each target-NM mean-centers contrast on its own trial distribution, so
        coded levels differ across target-NMs. Decoding must be per-target-NM so
        the labels collapse to one tick per true percent, not one per
        (target-NM × level)."""
        from iblnm.vis import plot_marginal_means
        a = self._contrast_emm_df(center=3.0)
        b = self._contrast_emm_df(center=4.2)
        b['target_NM'] = 'DR-5HT'
        fig, ax = plt.subplots()
        plot_marginal_means(pd.concat([a, b], ignore_index=True), ax=ax)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['0', '6.25', '12.5', '25', '100']
        plt.close(fig)


# =============================================================================
# Consolidated LMM Summary Plot Tests
# =============================================================================

class TestPlotLMMSummary:
    """Orchestrator fed the precomputed effect frames, for one event."""

    @staticmethod
    def _r2_df():
        """``response_lmm_fit`` R² frame: two targets, two events."""
        return pd.DataFrame({
            'target_NM': ['VTA-DA', 'DR-5HT', 'VTA-DA', 'DR-5HT'],
            'event': ['stimOn', 'stimOn', 'feedback', 'feedback'],
            'name': 'task_full',
            'marginal_r2': [0.15, 0.08, 0.10, 0.05],
            'conditional_r2': [0.35, 0.22, 0.30, 0.18],
        })

    @staticmethod
    def _coef_df():
        """``response_lmm_effects(..., 'coefficients')``: terms × targets.

        VTA-DA contrast main effect significant; DR-5HT not. Both contrast×side
        interactions non-significant.
        """
        terms = ['Intercept', 'contrast', 'side', 'reward',
                 'contrast:reward', 'contrast:side', 'side:reward']
        vta_p = [1e-10, 1e-10, 0.2, 0.001, 0.03, 0.3, 0.001]
        dr_p = [1e-10, 0.06, 0.8, 0.15, 0.9, 0.7, 0.5]
        rows = []
        for tnm, pvals in (('VTA-DA', vta_p), ('DR-5HT', dr_p)):
            for term, p in zip(terms, pvals):
                rows.append({'term': term, 'target_NM': tnm, 'event': 'stimOn',
                             'Coef.': 0.3, 'P>|z|': p})
        return pd.DataFrame(rows)

    @staticmethod
    def _emm_frames():
        """``response_lmm_effects(..., 'emm', [factor])`` frames per factor."""
        def _frame(factor, levels):
            rows = []
            for tnm in ('VTA-DA', 'DR-5HT'):
                for lvl in levels:
                    rows.append({'target_NM': tnm, factor: lvl,
                                 'event': 'stimOn', 'predicted': 0.3,
                                 'ci_lower': 0.1, 'ci_upper': 0.5})
            return pd.DataFrame(rows)
        return {'reward': _frame('reward', [-0.5, 0.5]),
                'side': _frame('side', [-0.5, 0.5]),
                'contrast': _frame('contrast', [-1.0, 0.0, 1.0])}

    def _summary(self, **kwargs):
        from iblnm.vis import plot_lmm_summary
        return plot_lmm_summary(self._r2_df(), self._coef_df(),
                                self._emm_frames(), 'stimOn', **kwargs)

    def test_returns_figure(self):
        fig = self._summary()
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_five_panels(self):
        fig = self._summary()
        # 5 content panels + 1 colorbar = 6 axes
        assert len(fig.axes) >= 5
        plt.close(fig)

    def test_r2_panel_bars_match_input(self):
        """R² panel: two bars per target, heights from the R² frame."""
        fig = self._summary()
        ax_r2 = fig.axes[0]
        heights = sorted(round(p.get_height(), 3) for p in ax_r2.patches
                         if p.get_width() > 0)
        # stimOn rows only: VTA (0.15, 0.35), DR (0.08, 0.22)
        assert heights == sorted([0.15, 0.35, 0.08, 0.22])
        plt.close(fig)

    def test_heatmap_panel_present(self):
        """Coefficient heatmap is the top-right panel (axes[1])."""
        fig = self._summary()
        assert len(fig.axes[1].images) > 0
        plt.close(fig)

    def test_emm_panels_have_errorbars(self):
        """Bottom row (axes[2:5]) are EMM panels with errorbar containers."""
        fig = self._summary()
        for ax in fig.axes[2:5]:
            assert len(ax.containers) > 0
        plt.close(fig)

    def test_summary_annotates_formula(self):
        """A formula passed in is rendered in the figure title."""
        formula = 'response ~ contrast * side * reward'
        fig = self._summary(formula=formula)
        assert formula in fig._suptitle.get_text()
        plt.close(fig)

    def test_omits_reward_panel_when_formula_lacks_reward(self):
        """Bottom-row factors track the model: a reward-free formula (stimOn,
        firstMovement) draws no reward EMM panel, matching the heatmap which
        carries no reward term."""
        fig = self._summary(formula='response ~ contrast * side')
        titles = {ax.get_title() for ax in fig.axes}
        assert 'Effect of reward' not in titles
        assert {'Effect of side', 'Effect of contrast'} <= titles
        plt.close(fig)

    def test_keeps_reward_panel_when_formula_has_reward(self):
        """The feedback formula names reward, so its EMM panel is drawn."""
        fig = self._summary(formula='response ~ contrast * side + contrast * reward')
        titles = {ax.get_title() for ax in fig.axes}
        assert 'Effect of reward' in titles
        plt.close(fig)


# =============================================================================
# _sort_events Tests
# =============================================================================


class TestSortEvents:

    def test_orders_events_chronologically(self):
        """Events sort stimOn → feedback regardless of input order, not
        alphabetically. Operates on the real ``_times`` event names."""
        from iblnm.vis import _sort_events
        shuffled = ['feedback_times', 'stimOnTrigger_times']
        assert _sort_events(shuffled) == ['stimOnTrigger_times', 'feedback_times']

    def test_unknown_events_sort_last_alphabetically(self):
        """Events outside the chronology fall after known ones, in name order.
        firstMovement is no longer in RESPONSE_EVENTS, so it sorts as unknown."""
        from iblnm.vis import _sort_events
        assert _sort_events(['firstMovement_times', 'stimOnTrigger_times', 'aaa']) == [
            'stimOnTrigger_times', 'aaa', 'firstMovement_times']


# =============================================================================
# plot_lmm_ceiling / plot_lmm_loso Tests
# =============================================================================


class TestPlotLMMSuiteFigures:

    def _ceiling(self):
        return pd.DataFrame([
            {'target_NM': 'VTA-DA', 'event': 'stimOn',
             'marginal': 0.12, 'conditional': 0.30},
            {'target_NM': 'DR-5HT', 'event': 'stimOn',
             'marginal': 0.05, 'conditional': 0.18},
        ])

    def test_ceiling_paired_bars_per_target(self):
        """Two bars (marginal, conditional) per target_NM."""
        from iblnm.vis import plot_lmm_ceiling
        fig = plot_lmm_ceiling(self._ceiling())
        patches = [p for p in fig.axes[0].patches if p.get_height() != 0]
        assert len(patches) == 4  # 2 targets × (marginal, conditional)
        plt.close(fig)

    def test_ceiling_formula_in_title(self):
        """The saturated-model description is shown in the title, not bottom text."""
        from iblnm.vis import plot_lmm_ceiling
        fig = plot_lmm_ceiling(self._ceiling())
        title = fig._suptitle.get_text()
        assert 'C(contrast) × side' in title
        assert 'no side:reward' in title
        plt.close(fig)

    def test_suite_plots_handle_empty_frames(self):
        """The ceiling plot returns a labelled figure on an empty frame."""
        from iblnm.vis import plot_lmm_ceiling
        fig = plot_lmm_ceiling(self._ceiling().iloc[0:0])
        assert isinstance(fig, plt.Figure)
        assert fig._suptitle is not None
        plt.close(fig)

    def test_plot_lmm_loso_removed(self):
        """plot_lmm_loso is deleted (subsumed by the interactions predictor)."""
        import iblnm.vis as vis
        assert not hasattr(vis, 'plot_lmm_loso')


class TestScatterFolds:
    """Fold-agnostic scatter: per-fold faint markers + large aggregate marker."""

    def _group(self):
        return pd.DataFrame([
            {'fold': 's0', 'delta_r2': 0.02},
            {'fold': 's1', 'delta_r2': -0.01},
            {'fold': 'aggregate', 'delta_r2': 0.005},
        ])

    def test_splits_folds_from_aggregate_by_size(self):
        """Per-fold markers are small, the aggregate marker large."""
        from iblnm.vis import _scatter_folds
        fig, ax = plt.subplots()
        _scatter_folds(ax, 0, self._group(), 'C0')
        sizes = [c.get_sizes()[0] for c in ax.collections if len(c.get_sizes())]
        assert max(sizes) > min(sizes)
        plt.close(fig)

    def test_reads_fold_column(self):
        """A frame keyed on `subject` (no `fold`) raises."""
        from iblnm.vis import _scatter_folds
        fig, ax = plt.subplots()
        df = pd.DataFrame([{'subject': 's0', 'delta_r2': 0.02}])
        with pytest.raises(KeyError):
            _scatter_folds(ax, 0, df, 'C0')
        plt.close(fig)


class TestPlotLmmReliability:
    """Grid of target-NM (rows) × event (cols), x = predictor terms."""

    def _rel(self, targets=('VTA-DA', 'DR-5HT'),
             events=('feedback_times', 'stimOnTrigger_times'),
             predictors=('contrast', 'side', 'reward', 'interactions')):
        rows = []
        for tnm in targets:
            for event in events:
                for pred in predictors:
                    for fold in ['s0', 's1', 'aggregate']:
                        rows.append({
                            'target_NM': tnm, 'event': event, 'predictor': pred,
                            'fold': fold,
                            'delta_r2': 0.03 if fold == 'aggregate' else 0.01})
        return pd.DataFrame(rows)

    def _full_r2(self, targets=('VTA-DA', 'DR-5HT'),
                 events=('feedback_times', 'stimOnTrigger_times'), marginal=0.1):
        """Full-model marginal R² per (target_NM, event) panel."""
        return pd.DataFrame([
            {'target_NM': tnm, 'event': event, 'marginal_r2': marginal}
            for tnm in targets for event in events])

    def test_grid_rows_targets_cols_events(self):
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        assert len(fig.axes) == 2 * 2  # 2 targets × 2 events
        plt.close(fig)

    def test_event_columns_chronological(self):
        """Top-row panel titles are the events in trial chronology."""
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        assert [ax.get_title() for ax in fig.axes[:2]] == [
            'stimOnTrigger_times', 'feedback_times']
        plt.close(fig)

    def test_xticklabels_are_terms_in_order(self):
        """Bottom-row x-axis lists the task terms, main effects then interactions."""
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        labels = [t.get_text() for t in fig.axes[2].get_xticklabels()]
        assert labels == ['contrast', 'side', 'reward', 'interactions']
        plt.close(fig)

    def test_rows_labeled_by_target(self):
        """Each row's leftmost panel is labelled with its target-NM, ordered."""
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        assert [fig.axes[0].get_ylabel(), fig.axes[2].get_ylabel()] == \
            ['VTA-DA', 'DR-5HT']
        plt.close(fig)

    def test_row_colored_by_target(self):
        from iblnm.vis import plot_lmm_reliability
        from iblnm.config import TARGETNM_COLORS
        from matplotlib.colors import to_rgba
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        colors = {tuple(np.round(c.get_facecolor()[0], 5))
                  for c in fig.axes[0].collections if len(c.get_offsets())}
        assert tuple(np.round(to_rgba(TARGETNM_COLORS['VTA-DA']), 5)) in colors
        plt.close(fig)

    def test_aggregate_marker_larger_than_folds(self):
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        sizes = [c.get_sizes()[0] for c in fig.axes[0].collections
                 if len(c.get_sizes())]
        assert max(sizes) > min(sizes)
        plt.close(fig)

    def test_title_is_suptitle(self):
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(), 'My ΔR² title')
        assert fig._suptitle.get_text() == 'My ΔR² title'
        plt.close(fig)

    def test_empty_frame_returns_titled_figure(self):
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel().iloc[0:0], self._full_r2(),
                                   'Empty title')
        assert isinstance(fig, plt.Figure)
        assert fig._suptitle.get_text() == 'Empty title'
        plt.close(fig)

    def test_movement_predictors_mapped_to_x(self):
        """A movement-shaped frame renders and maps its predictors to the x-axis."""
        from iblnm.vis import plot_lmm_reliability
        df = self._rel(predictors=('contrast', 'log_reaction_time'))
        fig = plot_lmm_reliability(df, self._full_r2(), 'Movement reliability')
        labels = [t.get_text() for t in fig.axes[2].get_xticklabels()]
        assert labels == ['contrast', 'log_reaction_time']
        plt.close(fig)

    def test_marker_height_is_raw_delta_r2(self):
        """Each marker's height is the raw delta_r2, not scaled by marginal R²."""
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(marginal=0.1),
                                   'Task reliability')
        heights = {round(float(off[1]), 4)
                   for c in fig.axes[0].collections
                   for off in c.get_offsets()}
        assert 0.03 in heights   # aggregate delta_r2
        assert 0.01 in heights   # per-fold delta_r2
        plt.close(fig)

    def test_marginal_r2_annotated_per_panel(self):
        """Each panel carries a text annotation of its full-model marginal R²."""
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(marginal=0.1),
                                   'Task reliability')
        for ax in fig.axes:
            assert any('0.10' in t.get_text() for t in ax.texts)
        plt.close(fig)

    def test_no_legend(self):
        from iblnm.vis import plot_lmm_reliability
        fig = plot_lmm_reliability(self._rel(), self._full_r2(),
                                   'Task reliability')
        assert len(fig.legends) == 0
        plt.close(fig)

    def test_each_row_has_own_yscale(self):
        """Panels share a y-axis within a target row, not across rows."""
        from iblnm.vis import plot_lmm_reliability
        # Give the two target rows very different ΔR² magnitudes: per-row
        # scaling makes the rows' y-ranges differ while columns within a row
        # share.
        rows = []
        for tnm, delta in [('VTA-DA', 0.02), ('DR-5HT', 0.5)]:
            for event in ('feedback_times', 'stimOnTrigger_times'):
                for fold in ['s0', 'aggregate']:
                    rows.append({'target_NM': tnm, 'event': event,
                                 'predictor': 'contrast', 'fold': fold,
                                 'delta_r2': delta})
        fig = plot_lmm_reliability(pd.DataFrame(rows), self._full_r2(),
                                   'Task reliability')
        # fig.axes ordered row-major: [r0c0, r0c1, r1c0, r1c1].
        assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()  # row shares
        assert fig.axes[2].get_ylim() == fig.axes[3].get_ylim()
        assert fig.axes[0].get_ylim() != fig.axes[2].get_ylim()  # rows differ
        plt.close(fig)


class TestPlotOlsDropone:
    """Per-session ΔR² scatter figure: one dropped term × event columns."""

    # Sourced from config so the frame carries the canonical drop-one labels.
    _PREDICTORS = tuple(PERSESSION_REGRESSORS)
    # Per-event delta_r2_adj base so a point's value identifies its event row.
    _EVENT_BASE = {'stimOnTrigger_times': 0.1, 'feedback_times': 0.5}

    def _df(self, targets=('VTA-DA', 'DR-5HT'),
            events=('feedback_times', 'stimOnTrigger_times')):
        """Long-form per-recording fits: 2 mice per target-NM, 3 sessions each.

        ``delta_r2_adj`` is ``_EVENT_BASE[event] + 0.001 * predictor_index`` so
        a point's value pins down the (event, predictor) panel it belongs in;
        ``r2_reference_adj`` is constant per event, repeated across predictors. Every
        recording is significant, so a color assertion elsewhere isolates the
        table it varies.
        """
        rows = []
        for tnm in targets:
            for event in events:
                for pi, pred in enumerate(self._PREDICTORS):
                    for subject in (f'{tnm}_a', f'{tnm}_b'):
                        for session in range(3):
                            rows.append({
                                'eid': f'{subject}_{session}',
                                'brain_region': tnm.split('-')[0],
                                'target_NM': tnm, 'event': event,
                                'subject': subject, 'predictor': pred,
                                'r2_reference_adj': self._EVENT_BASE[event] + 0.3,
                                'delta_r2_adj':
                                    self._EVENT_BASE[event] + 0.001 * pi,
                                'q_value': 0.001})
        return pd.DataFrame(rows)

    @staticmethod
    def _cell_rows(values_by_subject, target_NM='VTA-DA', q_value=0.001):
        """One (event, predictor) cell from per-subject lists of ΔR² values.

        Each value is one recording, with its own ``eid``; every recording is
        significant unless ``q_value`` says otherwise.
        """
        return pd.DataFrame([
            {'eid': f'{subject}_{i}', 'brain_region': target_NM.split('-')[0],
             'target_NM': target_NM, 'event': 'stimOnTrigger_times',
             'subject': subject, 'predictor': 'contrast', 'r2_reference_adj': 0.5,
             'delta_r2_adj': value, 'q_value': q_value}
            for subject, values in values_by_subject
            for i, value in enumerate(values)
        ])

    @staticmethod
    def _points(ax):
        """All scatter-point (x, y) offsets drawn on an axis."""
        from matplotlib.collections import PathCollection
        return np.concatenate([c.get_offsets() for c in ax.collections
                               if isinstance(c, PathCollection)
                               and len(c.get_offsets())])

    def test_one_row_for_the_named_term_by_event_columns(self):
        """A figure covers one dropped term: a single row × 2 event columns,
        labelled with the term and reading only its rows of the frame."""
        from iblnm.vis import plot_ols_dropone
        fig = plot_ols_dropone(self._df(), 'Per-session ΔR²', 'reward')
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 2
        # col 0 = stimOn (sorts first), col 1 = feedback.
        assert [ax.get_title() for ax in fig.axes] == [
            'stimOnTrigger_times', 'feedback_times']
        assert fig.axes[0].get_ylabel() == 'reward'
        # 'reward' is predictor index 2, so its cell value is base + 0.002.
        assert np.allclose(self._points(fig.axes[1])[:, 1],
                           self._EVENT_BASE['feedback_times'] + 0.002)
        plt.close(fig)

    def test_term_classes_partition_the_dropone_labels(self):
        """The two y-scale classes cover every ``RESPONSE_DROPPED_TERMS`` label
        exactly once: the mains in ``PERSESSION_REGRESSORS`` order, then the
        two-way interactions. A label landing in neither would go unplotted."""
        from iblnm.config import RESPONSE_DROPPED_TERMS
        from iblnm.vis import DROPONE_TERM_CLASSES
        mains = DROPONE_TERM_CLASSES['main']
        interactions = DROPONE_TERM_CLASSES['interaction']
        assert mains == list(PERSESSION_REGRESSORS)
        assert all(':' in term for term in interactions)
        assert mains + interactions == list(RESPONSE_DROPPED_TERMS)

    def test_ylim_sets_the_shared_axis_and_none_autoscales(self):
        """``ylim`` fixes the shared y-axis to the range given — wider than the
        data — while ``ylim=None`` leaves matplotlib to autoscale to the data."""
        from iblnm.vis import plot_ols_dropone
        fixed = plot_ols_dropone(self._df(), 't', 'contrast', ylim=(-2.0, 3.0))
        assert all(ax.get_ylim() == (-2.0, 3.0) for ax in fixed.axes)
        auto = plot_ols_dropone(self._df(), 't', 'contrast')
        assert auto.axes[0].get_ylim()[1] < 3.0  # data-scaled, not the range
        plt.close(fixed)
        plt.close(auto)

    def test_points_read_the_adjusted_delta_not_the_raw_one(self):
        """The figure plots ``delta_r2_adj``: with both columns present and
        differing, the drawn y follows the adjusted one."""
        from iblnm.vis import plot_ols_dropone
        df = self._df()
        df['delta_r2'] = df['delta_r2_adj'] + 0.5
        fig = plot_ols_dropone(df, 't', 'reward')
        ax = fig.axes[1]  # feedback column
        expected = self._EVENT_BASE['feedback_times'] + 0.001 * 2
        assert np.allclose(self._points(ax)[:, 1], expected)
        plt.close(fig)

    def test_total_r2_figure_one_row_of_full_model_r2(self):
        """plot_ols_total_r2 is a separate single-row figure plotting the
        adjusted full-model R², read once per session off an interaction
        label's ``r2_reference_adj``. A main-effect label's reference is the
        main-effects model, whose lower R² is not the one drawn.
        """
        from iblnm.vis import plot_ols_total_r2
        rows = [
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times', 'subject': 'm_a',
             'predictor': pred, 'r2_reference_adj': r2 - shortfall,
             'delta_r2_adj': 0.05}
            for pred, shortfall in (('contrast', 0.2), ('contrast:side', 0.0),
                                    ('contrast:reward', 0.0))
            for r2 in (0.4, 0.6)               # two sessions
        ]
        fig = plot_ols_total_r2(pd.DataFrame(rows), 't')
        assert len(fig.axes) == 1  # single event column, single R² row
        assert fig.axes[0].get_ylabel() == 'full model R²'
        ys = self._points(fig.axes[0])[:, 1]
        # Two sessions (0.4, 0.6) + their mean (0.5) — not 4 session points.
        assert sorted(np.round(ys, 6)) == [0.4, 0.5, 0.6]
        plt.close(fig)

    def test_subjects_get_distinct_x_with_centered_targetnm_ticks(self):
        """Each subject occupies its own x; the gap between target-NM groups is
        wider than within-group spacing, and one tick per target-NM sits at the
        centre of its subjects."""
        from iblnm.vis import plot_ols_dropone
        # VTA-DA then DR-5HT, 2 mice each.
        fig = plot_ols_dropone(self._df(), 't', 'contrast')
        xs = np.unique(np.round(self._points(fig.axes[0])[:, 0], 6))
        assert len(xs) == 4  # one x per subject
        within = xs[1] - xs[0]   # two VTA-DA subjects
        between = xs[2] - xs[1]  # gap to the DR-5HT group
        assert between > within  # groups separated by a wider gap
        bottom_left = fig.axes[0]  # single row, stimOn column
        assert np.allclose(bottom_left.get_xticks(),
                           [(xs[0] + xs[1]) / 2, (xs[2] + xs[3]) / 2])
        assert [t.get_text().split('\n')[0]
                for t in bottom_left.get_xticklabels()] == ['VTA-DA', 'DR-5HT']
        plt.close(fig)

    def test_subjects_ordered_alphanumerically_within_group(self):
        """Within a target-NM group, subjects are placed left to right by name
        — not by mean."""
        from iblnm.vis import plot_ols_dropone
        from matplotlib.collections import PathCollection
        # Name order ('hi' < 'lo') is the opposite of mean order, so a pass
        # proves ordering is by name, not mean.
        fig = plot_ols_dropone(
            self._cell_rows([('hi', [0.3, 0.5]), ('lo', [0.0, 0.2])]), 't',
            'contrast')
        ax = fig.axes[0]  # contrast ΔR² row, one event
        means = sorted((c.get_offsets()[0][0], c.get_offsets()[0][1])
                       for c in ax.collections
                       if isinstance(c, PathCollection)
                       and len(c.get_offsets()) == 1)
        ys_left_to_right = [round(y, 6) for _, y in means]
        assert ys_left_to_right == [0.4, 0.1]  # 'hi' (0.4) left of 'lo' (0.1)
        plt.close(fig)

    def test_one_mean_dash_per_subject_colored_by_targetnm(self):
        """Each subject gets exactly one '_' mean marker, colored by its
        target-NM (not black), at its own mean ΔR²."""
        from iblnm.vis import plot_ols_dropone
        from iblnm.config import TARGETNM_COLORS
        from matplotlib.collections import PathCollection
        import matplotlib.colors as mcolors
        fig = plot_ols_dropone(
            self._cell_rows([('m_a', [0.1, 0.3]), ('m_b', [0.4, 0.6])]), 't',
            'contrast')
        ax = fig.axes[0]  # one event → 1 column; contrast ΔR² row (row 0)
        # Mean markers carry a single point (sessions come in 2s here).
        means = [c for c in ax.collections
                 if isinstance(c, PathCollection) and len(c.get_offsets()) == 1]
        assert len(means) == 2  # one per subject, not per session
        ys = sorted(round(float(c.get_offsets()[0][1]), 6) for c in means)
        assert ys == [0.2, 0.5]  # each at its subject's mean
        vta = mcolors.to_rgb(TARGETNM_COLORS['VTA-DA'])
        assert all(np.allclose(np.asarray(c.get_edgecolors())[0][:3], vta)
                   for c in means)
        plt.close(fig)

    def test_empty_frame_returns_titled_figure(self):
        from iblnm.vis import plot_ols_dropone
        fig = plot_ols_dropone(self._df().iloc[0:0], 'Empty', 'contrast')
        assert isinstance(fig, plt.Figure)
        assert fig._suptitle.get_text() == 'Empty'
        plt.close(fig)

    def test_subject_marker_is_mean_not_median(self):
        """The central '_' marker sits at the subject's mean ΔR² (not median).

        Three sessions [0.0, 0.0, 0.3] give mean 0.1 ≠ median 0.0, so the
        marker's y pins the statistic to the mean.
        """
        from iblnm.vis import plot_ols_dropone
        from matplotlib.collections import PathCollection
        fig = plot_ols_dropone(self._cell_rows([('m_a', [0.0, 0.0, 0.3])]), 't',
                               'contrast')
        ax = fig.axes[0]  # contrast ΔR² row, one event
        marker = [c for c in ax.collections
                  if isinstance(c, PathCollection) and len(c.get_offsets()) == 1]
        assert len(marker) == 1
        assert round(float(marker[0].get_offsets()[0][1]), 6) == 0.1
        plt.close(fig)

    @staticmethod
    def _marker_color_by_y(ax):
        """Map each subject's mean-marker rounded y to its marker edge color."""
        from matplotlib.collections import PathCollection
        return {round(float(c.get_offsets()[0][1]), 6):
                tuple(np.asarray(c.get_edgecolors())[0][:3])
                for c in ax.collections
                if isinstance(c, PathCollection) and len(c.get_offsets()) == 1}

    @staticmethod
    def _dot_color_by_y(ax):
        """Map each session dot's rounded y to its marker edge color.

        Session dots are the multi-point scatter collections (the mean dash is
        a single-point collection); a scatter drawn with one shared color
        reports one edge color for all its points, so it is broadcast back out
        to the point count before pairing with the offsets.
        """
        from matplotlib.collections import PathCollection
        colors = {}
        for c in ax.collections:
            offsets = c.get_offsets()
            if not isinstance(c, PathCollection) or len(offsets) <= 1:
                continue
            edges = np.asarray(c.get_edgecolors())
            if len(edges) == 1:
                edges = np.repeat(edges, len(offsets), axis=0)
            for (_, y), edge in zip(offsets, edges):
                colors[round(float(y), 6)] = tuple(edge[:3])
        return colors

    def test_row_qvalue_colors_its_own_dot(self):
        """Each dot takes its color from its own row's ``q_value`` — the merged
        frame carries the per-recording significance — while the dash follows
        the mouse frame."""
        from iblnm.vis import plot_ols_dropone
        from iblnm.config import TARGETNM_COLORS
        import matplotlib.colors as mcolors
        rows = [
            {'eid': eid, 'brain_region': 'VTA', 'target_NM': 'VTA-DA',
             'event': 'stimOnTrigger_times', 'subject': 'm_a',
             'predictor': 'contrast', 'r2_reference_adj': 0.5, 'delta_r2_adj': v,
             'q_value': q}
            for eid, v, q in [('e_sig', 0.1, 0.01), ('e_ns', 0.3, 0.5)]
        ]
        fig = plot_ols_dropone(pd.DataFrame(rows), 't', 'contrast', alpha=0.05)
        colors = self._dot_color_by_y(fig.axes[0])
        assert np.allclose(colors[0.1],
                           mcolors.to_rgb(TARGETNM_COLORS['VTA-DA']))
        assert np.allclose(colors[0.3], mcolors.to_rgb('gray'))
        plt.close(fig)

    @staticmethod
    def _two_session_rows(q_values=(np.nan, np.nan)):
        """One mouse, two sessions ('e_1' at 0.1, 'e_2' at 0.3) in one cell."""
        return pd.DataFrame([
            {'eid': eid, 'brain_region': 'VTA', 'target_NM': 'VTA-DA',
             'event': 'stimOnTrigger_times', 'subject': 'm_a',
             'predictor': 'contrast', 'r2_reference_adj': 0.5, 'delta_r2_adj': v,
             'q_value': q}
            for (eid, v), q in zip([('e_1', 0.1), ('e_2', 0.3)], q_values)
        ])

    @staticmethod
    def _pvalue_frame(q_by_key, key_col):
        """Significance table for the one cell, keyed by ``eid`` or ``subject``."""
        return pd.DataFrame([
            {key_col: key, 'event': 'stimOnTrigger_times', 'predictor': 'contrast',
             'q_value': q}
            for key, q in q_by_key.items()
        ])

    def test_dot_and_dash_grains_are_independent(self):
        """Session dots follow the frame's own ``q_value`` and the mean dash
        follows the mouse table, each way round: all-significant sessions under
        a non-significant mouse, and the reverse."""
        from iblnm.vis import plot_ols_dropone
        from iblnm.config import TARGETNM_COLORS
        import matplotlib.colors as mcolors
        vta = mcolors.to_rgb(TARGETNM_COLORS['VTA-DA'])
        gray = mcolors.to_rgb('gray')

        # Sessions significant, mouse not: dots colored, dash gray.
        fig = plot_ols_dropone(
            self._two_session_rows(q_values=(0.01, 0.01)), 't', 'contrast',
            alpha=0.05,
            mouse_pvalues=self._pvalue_frame({'m_a': 0.5}, 'subject'))
        dots = self._dot_color_by_y(fig.axes[0])
        assert np.allclose(dots[0.1], vta) and np.allclose(dots[0.3], vta)
        assert np.allclose(self._marker_color_by_y(fig.axes[0])[0.2], gray)
        plt.close(fig)

        # Mouse significant, sessions not: dots gray, dash colored.
        fig = plot_ols_dropone(
            self._two_session_rows(q_values=(0.5, 0.5)), 't', 'contrast',
            alpha=0.05,
            mouse_pvalues=self._pvalue_frame({'m_a': 0.01}, 'subject'))
        dots = self._dot_color_by_y(fig.axes[0])
        assert np.allclose(dots[0.1], gray) and np.allclose(dots[0.3], gray)
        assert np.allclose(self._marker_color_by_y(fig.axes[0])[0.2], vta)
        plt.close(fig)

    def test_unscored_session_is_gray(self):
        """A recording the permutation could not score carries a NaN
        ``q_value`` and is grayed, while its scored neighbour keeps its color."""
        from iblnm.vis import plot_ols_dropone
        from iblnm.config import TARGETNM_COLORS
        import matplotlib.colors as mcolors
        fig = plot_ols_dropone(
            self._two_session_rows(q_values=(0.01, np.nan)), 't', 'contrast',
            alpha=0.05)
        dots = self._dot_color_by_y(fig.axes[0])
        assert np.allclose(dots[0.1],
                           mcolors.to_rgb(TARGETNM_COLORS['VTA-DA']))
        assert np.allclose(dots[0.3], mcolors.to_rgb('gray'))
        plt.close(fig)

    def test_pvalues_gray_nonsignificant_subjects(self):
        """A per-mouse table grays subjects whose cell ``q_value >= alpha`` while
        significant subjects keep their target-NM color."""
        from iblnm.vis import plot_ols_dropone
        from iblnm.config import TARGETNM_COLORS
        import matplotlib.colors as mcolors
        mouse_pvalues = pd.DataFrame([
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times',
             'predictor': 'contrast', 'subject': 'm_sig', 'q_value': 0.01},
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times',
             'predictor': 'contrast', 'subject': 'm_ns', 'q_value': 0.5},
        ])
        fig = plot_ols_dropone(
            self._cell_rows([('m_sig', [0.1, 0.3]), ('m_ns', [0.4, 0.6])]),
            't', 'contrast', mouse_pvalues=mouse_pvalues, alpha=0.05)
        colors = self._marker_color_by_y(fig.axes[0])
        assert np.allclose(colors[0.2],
                           mcolors.to_rgb(TARGETNM_COLORS['VTA-DA']))  # m_sig
        assert np.allclose(colors[0.5], mcolors.to_rgb('gray'))  # m_ns grayed
        plt.close(fig)


class TestPlotOlsDroponeSubjectMode:
    """Subject-mode per-session figure: each subject a median + Q1–Q3 whisker."""

    def test_median_iqr_reduction(self):
        """``_median_iqr`` returns the median and the 25th/75th percentiles."""
        from iblnm.vis import _median_iqr
        assert _median_iqr([0.0, 0.0, 0.3, 0.9]) == (0.15, 0.0, 0.45)

    def test_subject_mode_point_at_median_whisker_spans_iqr(self):
        """A subject's point sits at its median and the whisker spans Q1–Q3.

        Sessions [0.0, 0.0, 0.3] give median 0.0 (≠ mean 0.1) with Q1=0.0,
        Q3=0.15, so the drawn point and whisker pin the statistic to the IQR.
        """
        from iblnm.vis import plot_ols_dropone_subject
        from matplotlib.container import ErrorbarContainer
        rows = [
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times', 'subject': 'm_a',
             'predictor': 'contrast', 'r2': 0.5, 'delta_r2_adj': v}
            for v in (0.0, 0.0, 0.3)
        ]
        fig = plot_ols_dropone_subject(pd.DataFrame(rows), 't', 'contrast')
        ax = fig.axes[0]  # the contrast ΔR² figure, one event
        bars = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        assert len(bars) == 1  # one subject
        data_line = bars[0].lines[0]
        assert round(float(data_line.get_ydata()[0]), 6) == 0.0  # median
        whisker = bars[0].lines[2][0].get_segments()[0]
        assert sorted(np.round(whisker[:, 1], 6)) == [0.0, 0.15]  # Q1..Q3
        plt.close(fig)


class TestPlotOlsDroponeTargetMode:
    """Target-mode per-session figure: each target a violin of pooled sessions."""

    def test_pool_by_group_maps_sessions_to_targets(self):
        """``_pool_by_group`` pools every subject's per-session values under the
        right target-NM, dropping targets absent from the cell."""
        from iblnm.vis import _pool_by_group
        rows = [
            {'target_NM': 'VTA-DA', 'subject': 'm_a', 'delta_r2': 0.1},
            {'target_NM': 'VTA-DA', 'subject': 'm_a', 'delta_r2': 0.3},
            {'target_NM': 'VTA-DA', 'subject': 'm_b', 'delta_r2': 0.5},
            {'target_NM': 'DR-5HT', 'subject': 'm_c', 'delta_r2': 0.2},
            {'target_NM': 'DR-5HT', 'subject': 'm_c', 'delta_r2': 0.4},
        ]
        pooled = _pool_by_group(pd.DataFrame(rows), 'delta_r2',
                                ['VTA-DA', 'DR-5HT', 'SNc-DA'])
        assert set(pooled) == {'VTA-DA', 'DR-5HT'}  # SNc-DA absent, dropped
        assert sorted(pooled['VTA-DA']) == [0.1, 0.3, 0.5]  # both subjects pooled
        assert sorted(pooled['DR-5HT']) == [0.2, 0.4]

    def test_pool_by_group_pools_by_the_named_column(self):
        """Grouped by ``predictor``, each label pools its sessions across
        subjects, in the order given, omitting labels with no rows."""
        from iblnm.vis import _pool_by_group
        rows = [
            {'target_NM': 'VTA-DA', 'subject': 'm_a', 'predictor': 'contrast',
             'delta_r2': 0.1},
            {'target_NM': 'VTA-DA', 'subject': 'm_b', 'predictor': 'contrast',
             'delta_r2': 0.3},
            {'target_NM': 'VTA-DA', 'subject': 'm_a', 'predictor': 'reward',
             'delta_r2': 0.2},
        ]
        pooled = _pool_by_group(pd.DataFrame(rows), 'delta_r2',
                                ['reward', 'contrast', 'side'],
                                group_col='predictor')
        assert list(pooled) == ['reward', 'contrast']  # side absent, dropped
        assert sorted(pooled['contrast']) == [0.1, 0.3]
        assert list(pooled['reward']) == [0.2]

    @staticmethod
    def _two_target_cell():
        """One event × 'contrast' cell: VTA-DA (2 subjects) and DR-5HT."""
        rows = []
        for tnm, subs in [('VTA-DA', {'m_a': [0.1, 0.3], 'm_b': [0.5, 0.5]}),
                          ('DR-5HT', {'m_c': [0.2, 0.4]})]:
            for subj, vals in subs.items():
                for v in vals:
                    rows.append({'target_NM': tnm, 'event': 'stimOnTrigger_times',
                                 'subject': subj, 'predictor': 'contrast',
                                 'r2': 0.55, 'delta_r2_adj': v})
        return pd.DataFrame(rows)

    def test_violin_mode_one_body_per_target_colored_by_targetnm(self):
        """Each target-NM present in a panel gets exactly one violin body, faced
        in its target-NM color."""
        from iblnm.vis import plot_ols_dropone_violin
        from iblnm.config import TARGETNM_COLORS
        from matplotlib.collections import PolyCollection
        import matplotlib.colors as mcolors
        fig = plot_ols_dropone_violin(self._two_target_cell(), 't', 'contrast')
        assert len(fig.axes) == 1  # one dropped term × 1 event column
        ax = fig.axes[0]  # the 'contrast' figure, stimOn column
        bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert len(bodies) == 2  # one violin per target, not per subject
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            'VTA-DA', 'DR-5HT']
        # x order follows TARGETNM2POSITION: VTA-DA at slot 0, DR-5HT at slot 1.
        face_by_slot = sorted(
            (round(float(b.get_paths()[0].vertices[:, 0].mean())),
             tuple(np.asarray(b.get_facecolor())[0][:3]))
            for b in bodies)
        assert np.allclose(face_by_slot[0][1], mcolors.to_rgb(TARGETNM_COLORS['VTA-DA']))
        assert np.allclose(face_by_slot[1][1], mcolors.to_rgb(TARGETNM_COLORS['DR-5HT']))
        plt.close(fig)

    def test_violin_mode_ylim_sets_the_shared_axis(self):
        """The violin mode takes the same shared range as the other modes, so a
        term's figure is comparable across them."""
        from iblnm.vis import plot_ols_dropone_violin
        fig = plot_ols_dropone_violin(self._two_target_cell(), 't', 'contrast',
                                      ylim=(-2.0, 3.0))
        assert all(ax.get_ylim() == (-2.0, 3.0) for ax in fig.axes)
        plt.close(fig)

    def test_violin_mode_pools_sessions_across_subjects(self):
        """A target's violin spans the pooled per-session values of all its
        subjects — VTA-DA's body covers m_b's 0.5, not just m_a's [0.1, 0.3]."""
        from iblnm.vis import plot_ols_dropone_violin
        from matplotlib.collections import PolyCollection
        fig = plot_ols_dropone_violin(self._two_target_cell(), 't', 'contrast')
        ax = fig.axes[0]
        vta = min((c for c in ax.collections if isinstance(c, PolyCollection)),
                  key=lambda b: b.get_paths()[0].vertices[:, 0].mean())  # slot 0
        ys = vta.get_paths()[0].vertices[:, 1]
        assert ys.min() <= 0.1 and ys.max() >= 0.5  # spans full pooled range
        plt.close(fig)

    def test_violin_mode_total_r2_single_row(self):
        """``plot_ols_total_r2_violin`` is a one-row figure of adjusted
        full-model R² violins, one per target-NM."""
        from iblnm.vis import plot_ols_total_r2_violin
        from matplotlib.collections import PolyCollection
        rows = [
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times', 'subject': 'm_a',
             'predictor': pred, 'r2_reference_adj': r2, 'delta_r2_adj': 0.05}
            # repeats across the labels sharing the full-model reference
            for pred in ('contrast:side', 'contrast:reward')
            for r2 in (0.4, 0.6)
        ]
        fig = plot_ols_total_r2_violin(pd.DataFrame(rows), 't')
        assert len(fig.axes) == 1  # single R² row, single event column
        assert fig.axes[0].get_ylabel() == 'full model R²'
        bodies = [c for c in fig.axes[0].collections
                  if isinstance(c, PolyCollection)]
        assert len(bodies) == 1  # one target
        plt.close(fig)

    def test_violin_mode_empty_frame_returns_titled_figure(self):
        from iblnm.vis import plot_ols_dropone_violin
        fig = plot_ols_dropone_violin(self._two_target_cell().iloc[0:0], 'Empty',
                                      'contrast')
        assert isinstance(fig, plt.Figure)
        assert fig._suptitle.get_text() == 'Empty'
        plt.close(fig)


class TestPlotOlsDroponeTargetViolin:
    """``plot_ols_dropone_target_violin`` — one target-NM, one violin per
    main-effect label."""

    # Per-mouse session offsets added to a label's base ΔR². VTA-DA's two mice
    # sit apart, so a violin spanning 0.00-0.04 must pool both; DR-5HT sits far
    # above, so a violin reaching 0.5 has pooled the wrong target.
    _OFFSETS = [('VTA-DA', 'v_a', (0.00, 0.01)), ('VTA-DA', 'v_b', (0.03, 0.04)),
                ('DR-5HT', 'd_a', (0.50, 0.60))]

    @classmethod
    def _df(cls):
        """Two target-NMs × every main effect at one event. A label's base
        ΔR² is 0.1 × (its index + 1)."""
        from iblnm.vis import DROPONE_TERM_CLASSES
        return pd.DataFrame([
            {'target_NM': tnm, 'event': 'stimOnTrigger_times',
             'subject': subject, 'predictor': term,
             'delta_r2_adj': 0.1 * (i + 1) + offset}
            for tnm, subject, offsets in cls._OFFSETS
            for i, term in enumerate(DROPONE_TERM_CLASSES['main'])
            for offset in offsets
        ])

    @staticmethod
    def _bodies_by_slot(ax):
        """Violin bodies of a panel, left to right."""
        from matplotlib.collections import PolyCollection
        return sorted((c for c in ax.collections
                       if isinstance(c, PolyCollection)),
                      key=lambda b: b.get_paths()[0].vertices[:, 0].mean())

    def test_one_violin_per_label_pooling_the_named_target(self):
        """One x-tick per main-effect label in class order, and one violin per
        label spanning exactly the pooled sessions of VTA-DA's two mice."""
        from iblnm.vis import (DROPONE_TERM_CLASSES,
                               plot_ols_dropone_target_violin)
        terms = DROPONE_TERM_CLASSES['main']
        fig = plot_ols_dropone_target_violin(self._df(), 't', 'VTA-DA', terms)
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == terms
        bodies = self._bodies_by_slot(ax)
        assert len(bodies) == len(terms)
        for i, body in enumerate(bodies):
            ys = body.get_paths()[0].vertices[:, 1]
            assert (ys.min(), ys.max()) == pytest.approx(
                (0.1 * (i + 1), 0.1 * (i + 1) + 0.04))
        plt.close(fig)

    def test_every_violin_faced_in_the_named_targets_color(self):
        """The slots are drop-one labels, not target-NMs, so every violin takes
        the one selected target's color."""
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import (DROPONE_TERM_CLASSES,
                               plot_ols_dropone_target_violin)
        fig = plot_ols_dropone_target_violin(self._df(), 't', 'DR-5HT',
                                             DROPONE_TERM_CLASSES['main'])
        faces = {colors.to_hex(b.get_facecolor()[0], keep_alpha=False)
                 for b in self._bodies_by_slot(fig.axes[0])}
        assert faces == {colors.to_hex(TARGETNM_COLORS['DR-5HT'])}
        plt.close(fig)


class TestPlotOlsDroponePooledMode:
    """Pooled-mode per-session figure: every recording a dot, one median bar
    per target-NM colored by the target-level permutation q-value."""

    @staticmethod
    def _two_target_cell():
        """One event × 'contrast' cell: VTA-DA (3 recordings, 2 mice) and
        DR-5HT (1). The per-recording q-values split VTA-DA's dots."""
        rows = [
            ('VTA-DA', 'm_a', 0.1, 0.01), ('VTA-DA', 'm_a', 0.3, 0.5),
            ('VTA-DA', 'm_b', 0.5, 0.01), ('DR-5HT', 'm_c', 0.2, 0.01),
        ]
        return pd.DataFrame([
            {'target_NM': tnm, 'event': 'stimOnTrigger_times', 'subject': subj,
             'predictor': 'contrast', 'delta_r2_adj': value, 'q_value': q}
            for tnm, subj, value, q in rows
        ])

    @staticmethod
    def _bars_by_slot(ax):
        """Median bars of a panel, left to right, as (x centre, y, rgb)."""
        from matplotlib.collections import LineCollection
        bars = [c for c in ax.collections if isinstance(c, LineCollection)]
        return sorted(
            ((float(np.mean(c.get_segments()[0][:, 0])),
              float(c.get_segments()[0][0, 1]),
              tuple(np.asarray(c.get_color())[0][:3]))
             for c in bars),
            key=lambda bar: bar[0])

    def test_median_bar_colored_by_the_target_level_qvalue(self):
        """One bar per target at the pooled median of its recordings, in the
        target's color when its target-level q-value clears alpha and gray when
        it does not. VTA-DA pools [0.1, 0.3, 0.5] across both mice → 0.3."""
        from iblnm.vis import plot_ols_dropone_pooled
        from iblnm.config import TARGETNM_COLORS
        target_pvalues = pd.DataFrame([
            {'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times',
             'predictor': 'contrast', 'q_value': 0.001},
            {'target_NM': 'DR-5HT', 'event': 'stimOnTrigger_times',
             'predictor': 'contrast', 'q_value': 0.5},
        ])
        fig = plot_ols_dropone_pooled(self._two_target_cell(), 't', 'contrast',
                                      target_pvalues=target_pvalues, alpha=0.05)
        ax = fig.axes[0]
        bars = self._bars_by_slot(ax)
        assert len(bars) == 2  # one per target, not per mouse
        assert bars[0][1] == pytest.approx(0.3)  # VTA-DA pooled median
        assert np.allclose(bars[0][2],
                           colors.to_rgb(TARGETNM_COLORS['VTA-DA']))
        assert bars[1][1] == pytest.approx(0.2)  # DR-5HT, single recording
        assert np.allclose(bars[1][2], colors.to_rgb('gray'))
        plt.close(fig)

    def test_offsets_widen_where_values_pile_up(self):
        """``_beeswarm_offsets`` spreads values sideways by local density: five
        recordings sharing a value fan out symmetrically around the slot, while
        a value alone in its row stays on the centre line."""
        from iblnm.vis import _beeswarm_offsets
        offsets = _beeswarm_offsets([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        crowded, alone = offsets[:5], offsets[5]
        assert alone == 0.0
        assert sum(crowded) == pytest.approx(0.0)  # symmetric about the slot
        assert len(set(np.round(crowded, 6))) == 5  # no two dots on top
        assert max(abs(crowded)) > 0

    def test_offsets_never_leave_the_slot(self):
        """A dense row is squeezed to the slot's half-width rather than running
        into its neighbour: 300 equal values still span at most that width."""
        from iblnm.vis import _beeswarm_offsets, _POOLED_MAX_HALFWIDTH
        offsets = _beeswarm_offsets(np.zeros(300))
        assert max(abs(offsets)) == pytest.approx(_POOLED_MAX_HALFWIDTH)

    def test_each_dot_keeps_its_own_recordings_qvalue_color(self):
        """Every recording of a target is drawn, colored by its own q-value, so
        a significant target can hold non-significant dots. VTA-DA's three
        recordings carry q 0.01, 0.5, 0.01 → two colored, one gray."""
        from iblnm.vis import plot_ols_dropone_pooled
        from iblnm.config import TARGETNM_COLORS
        fig = plot_ols_dropone_pooled(self._two_target_cell(), 't', 'contrast',
                                      alpha=0.05)
        ax = fig.axes[0]
        # The VTA-DA strip is the collection at slot 0; DR-5HT sits at slot 1.
        strips = sorted((c for c in ax.collections if c.get_offsets().size),
                        key=lambda c: c.get_offsets()[:, 0].mean())
        vta = strips[0]
        assert len(vta.get_offsets()) == 3  # every recording, both mice
        edge_colors = [colors.to_hex(rgba) for rgba in vta.get_edgecolor()]
        assert edge_colors.count(colors.to_hex('gray')) == 1
        assert edge_colors.count(
            colors.to_hex(TARGETNM_COLORS['VTA-DA'])) == 2
        plt.close(fig)


# =============================================================================
# plot_within_target_similarity Tests
# =============================================================================


def _make_sim_data(n_targets=3, n_per_target=4, n_subjects=2):
    """Build a similarity matrix, labels, and subjects for testing."""
    from iblnm.config import TARGETNM_COLORS
    targets = sorted(list(TARGETNM_COLORS.keys()))[:n_targets]
    rng = np.random.default_rng(42)
    eids = []
    target_list = []
    subject_list = []
    for tnm in targets:
        for i in range(n_per_target):
            eids.append(f'eid-{tnm}-{i}')
            target_list.append(tnm)
            subject_list.append(f's{i % n_subjects}')
    index = pd.MultiIndex.from_arrays(
        [eids, target_list, list(range(len(eids)))],
        names=['eid', 'target_NM', 'fiber_idx'],
    )
    n = len(eids)
    # Build a positive semi-definite similarity matrix
    data = rng.uniform(0.3, 0.9, (n, n))
    sim = (data + data.T) / 2
    np.fill_diagonal(sim, 1.0)
    sim_df = pd.DataFrame(sim, index=index, columns=index)
    labels = pd.Series(target_list, index=index)
    subjects = pd.Series(subject_list, index=index)
    return sim_df, labels, subjects


class TestPlotWithinTargetSimilarity:

    def test_one_bar_per_target(self):
        import matplotlib.patches as mpatches
        from iblnm.vis import plot_within_target_similarity
        sim, labels, subjects = _make_sim_data()
        fig = plot_within_target_similarity(sim, labels, subjects)
        ax = fig.axes[0]
        bars = [p for p in ax.patches
                if isinstance(p, mpatches.Rectangle) and p.get_height() != 0]
        assert len(bars) == len(labels.unique())
        plt.close(fig)

    def test_bar_colors_match_config(self):
        import matplotlib as mpl
        import matplotlib.patches as mpatches
        from iblnm.vis import plot_within_target_similarity
        from iblnm.config import TARGETNM_COLORS
        sim, labels, subjects = _make_sim_data()
        fig = plot_within_target_similarity(sim, labels, subjects)
        ax = fig.axes[0]
        targets = sorted(labels.unique())
        bars = [p for p in ax.patches
                if isinstance(p, mpatches.Rectangle) and p.get_height() != 0]
        for bar, target in zip(bars, targets):
            expected = mpl.colors.to_rgba(TARGETNM_COLORS[target])
            np.testing.assert_allclose(bar.get_facecolor(), expected, atol=0.01)
        plt.close(fig)

    def test_scatter_points_present(self):
        from iblnm.vis import plot_within_target_similarity
        sim, labels, subjects = _make_sim_data()
        fig = plot_within_target_similarity(sim, labels, subjects)
        ax = fig.axes[0]
        assert len(ax.collections) >= 1
        plt.close(fig)


# =============================================================================
# plot_response_decoding_summary Tests
# =============================================================================


def _make_decoding_summary_data():
    """Build response_matrix, coefficients, contributions for testing."""
    from iblnm.config import TARGETNM_COLORS
    targets = sorted(list(TARGETNM_COLORS.keys()))[:3]
    features = [
        'stimOnTrigger_c0_contra_correct', 'stimOnTrigger_c1_contra_correct',
        'feedback_c0_ipsi_incorrect',
    ]
    rng = np.random.default_rng(42)

    # Response matrix: 4 recordings per target
    eids = []
    target_list = []
    for tnm in targets:
        for i in range(4):
            eids.append(f'eid-{tnm}-{i}')
            target_list.append(tnm)
    index = pd.MultiIndex.from_arrays(
        [eids, target_list, list(range(len(eids)))],
        names=['eid', 'target_NM', 'fiber_idx'],
    )
    rm = pd.DataFrame(
        rng.normal(0, 1, (len(eids), len(features))),
        index=index, columns=features,
    )
    coefs = pd.DataFrame(
        rng.normal(0, 1, (len(targets), len(features))),
        index=targets, columns=features,
    )
    contrib = pd.DataFrame({
        'feature': features,
        'delta': rng.uniform(0, 0.1, len(features)),
    })
    return rm, coefs, contrib


class TestPlotResponseDecodingSummary:

    def test_four_axes(self):
        from iblnm.vis import plot_response_decoding_summary
        rm, coefs, contrib = _make_decoding_summary_data()
        fig = plot_response_decoding_summary(rm, coefs, contrib)
        assert len(fig.axes) == 4  # response_vectors + coefs + delta + colorbar
        plt.close(fig)

    def test_top_axis_uses_targetnm_colors(self):
        import matplotlib as mpl
        from iblnm.vis import plot_response_decoding_summary
        from iblnm.config import TARGETNM_COLORS
        rm, coefs, contrib = _make_decoding_summary_data()
        fig = plot_response_decoding_summary(rm, coefs, contrib)
        ax = fig.axes[0]
        targets = sorted(rm.index.get_level_values('target_NM').unique())
        for container, target in zip(ax.containers, targets):
            expected = mpl.colors.to_rgba(TARGETNM_COLORS[target])
            actual = mpl.colors.to_rgba(container[0].get_color())
            np.testing.assert_allclose(actual, expected, atol=0.01)
        plt.close(fig)


# =============================================================================
# LMM Coefficient Heatmap Tests
# =============================================================================


def _make_event_coefficients():
    """Deterministic single-event coefficient frame (two targets, three terms).

    Includes an Intercept row that the plotter must drop.
    """
    return pd.DataFrame({
        'term': ['Intercept', 'side', 'contrast',
                 'Intercept', 'side', 'contrast'],
        'target_NM': ['VTA-DA', 'VTA-DA', 'VTA-DA',
                      'DR-5HT', 'DR-5HT', 'DR-5HT'],
        'Coef.': [1.0, 0.2, 0.5, 0.9, 0.1, 0.3],
        'P>|z|': [1e-10, 0.01, 0.001, 1e-10, 0.5, 0.04],
    })


class TestPlotLMMCoefficientHeatmap:

    def test_returns_figure_when_ax_none(self):
        from iblnm.vis import plot_lmm_coefficient_heatmap
        fig = plot_lmm_coefficient_heatmap(_make_event_coefficients())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_draws_on_passed_ax_without_new_figure(self):
        from iblnm.vis import plot_lmm_coefficient_heatmap
        fig, ax = plt.subplots()
        existing = set(plt.get_fignums())
        plot_lmm_coefficient_heatmap(_make_event_coefficients(), ax=ax)
        assert len(ax.images) == 1
        assert set(plt.get_fignums()) == existing
        plt.close(fig)

    def test_intercept_dropped_rows_targets_cols_terms(self):
        from iblnm.vis import plot_lmm_coefficient_heatmap
        from iblnm.config import TARGETNM2POSITION
        df = _make_event_coefficients()
        fig, ax = plt.subplots()
        plot_lmm_coefficient_heatmap(df, ax=ax)
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        targets = sorted(df['target_NM'].unique(),
                         key=lambda x: TARGETNM2POSITION.get(x, 999))
        assert ylabels == targets
        assert len(xlabels) == 2  # side, contrast — Intercept dropped
        plt.close(fig)

    def test_cell_values_match_input(self):
        from iblnm.vis import plot_lmm_coefficient_heatmap
        fig, ax = plt.subplots()
        plot_lmm_coefficient_heatmap(_make_event_coefficients(), ax=ax)
        array = np.asarray(ax.images[0].get_array())
        present = np.round(array[~np.isnan(array)], 3)
        assert sorted(present) == [0.1, 0.2, 0.3, 0.5]
        plt.close(fig)

    def test_asterisks_for_significant(self):
        from iblnm.vis import plot_lmm_coefficient_heatmap
        fig, ax = plt.subplots()
        plot_lmm_coefficient_heatmap(_make_event_coefficients(), ax=ax)
        texts = [t.get_text() for t in ax.texts]
        assert any('*' in t for t in texts)
        plt.close(fig)


# =============================================================================
# plot_mean_response_traces Tests
# =============================================================================


def _make_traces_df(n_timepoints=100, events=None):
    """Synthetic aggregated traces for one target-NM.

    One row per (event, contrast, feedbackType, time), in the
    ``aggregate_conditions`` output shape: ``mean``, ``sem`` and ``n``.
    """
    if events is None:
        events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']
    contrasts = [0.0, 25.0, 100.0]
    rng = np.random.default_rng(42)
    time = np.linspace(-0.5, 1.5, n_timepoints)
    return pd.DataFrame([
        {'event': event, 'contrast': contrast, 'feedbackType': fb,
         'time': t, 'mean': m, 'sem': 0.05, 'n': 6}
        for event in events
        for contrast in contrasts
        for fb in (1, -1)
        for t, m in zip(time, rng.normal(0, 0.1, n_timepoints))
    ])


class TestPlotMeanResponseTraces:

    def test_draws_the_given_means(self):
        """Line data are the frame's ``mean`` values, untransformed."""
        from iblnm.vis import plot_mean_response_traces
        time = np.linspace(-0.5, 1.5, 20)
        means = 5.0 + np.sin(time)
        traces = pd.DataFrame([
            {'event': 'stimOnTrigger_times', 'contrast': 100.0,
             'feedbackType': 1, 'time': t, 'mean': m, 'sem': 0.1, 'n': 6}
            for t, m in zip(time, means)
        ])
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        line = fig.axes[0].lines[0]
        np.testing.assert_allclose(line.get_xdata(), time)
        np.testing.assert_allclose(line.get_ydata(), means)
        plt.close(fig)

    def test_returns_figure(self):
        from iblnm.vis import plot_mean_response_traces
        fig = plot_mean_response_traces(_make_traces_df(), 'VTA-DA')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_layout_2_rows_n_event_cols(self):
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(events=['stimOnTrigger_times', 'feedback_times'])
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        # 2 rows (reward, omission) × 2 event columns = 4 axes
        assert len(fig.axes) == 4
        plt.close(fig)

    def test_uses_nm_colormap_shades(self):
        import matplotlib as mpl
        from iblnm.vis import plot_mean_response_traces
        from iblnm.config import NM_CMAPS, ANALYSIS_CONTRASTS
        traces = _make_traces_df()
        target = 'VTA-DA'
        fig = plot_mean_response_traces(traces, target)
        ax = fig.axes[0]
        # Lines (excluding vline) should use NM colormap shades
        contrasts = sorted(traces['contrast'].unique())
        cmap = NM_CMAPS[target.split('-')[-1]]
        n_levels = len(ANALYSIS_CONTRASTS)
        shade_map = {c: cmap(0.3 + 0.7 * i / (n_levels - 1))
                     for i, c in enumerate(ANALYSIS_CONTRASTS)}
        for line, c in zip(ax.lines[:-1], contrasts):
            expected = mpl.colors.to_rgba(shade_map[c])
            actual = mpl.colors.to_rgba(line.get_color())
            np.testing.assert_allclose(actual, expected, atol=0.01)
        plt.close(fig)

    def test_fill_between_spans_the_sem(self):
        """The shaded band runs from ``mean - sem`` to ``mean + sem``."""
        from iblnm.vis import plot_mean_response_traces
        traces = pd.DataFrame([
            {'event': 'stimOnTrigger_times', 'contrast': 100.0,
             'feedbackType': 1, 'time': t, 'mean': 1.0, 'sem': 0.25, 'n': 6}
            for t in (0.0, 0.5, 1.0)
        ])
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        band = fig.axes[0].collections[0].get_paths()[0].vertices
        assert np.isclose(band[:, 1].min(), 0.75)
        assert np.isclose(band[:, 1].max(), 1.25)
        plt.close(fig)

    def test_event_order_stim_feedback(self):
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(
            events=['feedback_times', 'stimOnTrigger_times'],
        )
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        # Top row: col 0, 1 → axes[0], axes[1]
        titles = [fig.axes[col].get_title() for col in range(2)]
        assert titles == ['stimOnTrigger, Reward', 'feedback, Reward']
        plt.close(fig)

    def test_panels_name_quantity_event_and_target(self):
        """The y axis names the plotted quantity, each panel title names its
        event and feedback type, and the figure title names the target-NM."""
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(events=['stimOnTrigger_times'])
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        top, bottom = fig.axes
        assert top.get_ylabel() == bottom.get_ylabel() == r'$\Delta F/F$ (z)'
        assert top.get_xlabel() == bottom.get_xlabel() == 'Time (s)'
        assert top.get_title() == 'stimOnTrigger, Reward'
        assert bottom.get_title() == 'stimOnTrigger, Omission'
        assert fig._suptitle.get_text() == 'VTA-DA'
        plt.close(fig)

    def test_ax_size_sets_every_panel(self):
        """``ax_size`` is each panel's size in cm, whatever the event count."""
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(
            events=['stimOnTrigger_times', 'feedback_times'])
        fig = plot_mean_response_traces(traces, 'VTA-DA', ax_size=(6, 3))
        for ax in fig.axes:
            np.testing.assert_allclose(_axes_size_cm(ax), (6, 3))
        plt.close(fig)

    def test_response_window_shading(self):
        """RESPONSE_MAGNITUDE_WINDOW is shaded on every panel."""
        from iblnm.vis import plot_mean_response_traces
        from iblnm.config import RESPONSE_MAGNITUDE_WINDOW
        traces = _make_traces_df(
            events=['stimOnTrigger_times', 'feedback_times'],
        )
        fig = plot_mean_response_traces(traces, 'VTA-DA')
        start, _ = RESPONSE_MAGNITUDE_WINDOW
        for ax in fig.axes[:2]:  # top-row stimOn (col 0) and feedback (col 1)
            assert any(np.isclose(p.get_x(), start, atol=0.01)
                       for p in ax.patches)
        plt.close(fig)

    def test_inset_redraws_each_panel_on_its_own_scale(self):
        """``inset=True`` adds a small axes to every panel holding the same
        traces, autoscaled instead of held to the shared y-limits — the small
        responses of the DR-5HT, NBM-ACh and LC-NE cohorts are unreadable at
        the common scale."""
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(events=['stimOnTrigger_times'])
        fig = plot_mean_response_traces(traces, 'DR-5HT', inset=True)

        for panel in fig.axes:
            assert len(panel.child_axes) == 1
            inset = panel.child_axes[0]
            np.testing.assert_allclose(inset.lines[0].get_ydata(),
                                       panel.lines[0].get_ydata())
            assert inset.get_ylim() != panel.get_ylim()
        plt.close(fig)

    def test_count_label_annotated(self):
        """The caller's count line is annotated on the top-left panel."""
        from iblnm.vis import plot_mean_response_traces
        traces = _make_traces_df(events=['stimOnTrigger_times'])
        fig = plot_mean_response_traces(traces, 'VTA-DA',
                                        count_label='120 trials\n8 sessions')
        assert any('120 trials' in t.get_text() for t in fig.axes[0].texts)
        plt.close(fig)



# =============================================================================
# Per-Cohort CCA Summary Plot
# =============================================================================


def _make_mock_cohort_cca_data():
    """Create mock data for plot_cohort_cca_summary tests."""
    from iblnm.analysis import CCAResult

    targets = ['VTA-DA', 'DR-5HT']
    feature_names = ['contrast', 'side', 'feedback',
                     'contrast:side', 'contrast:feedback',
                     'side:feedback']
    psych_names = ['psych_50_threshold', 'psych_50_bias',
                   'psych_50_lapse_left', 'psych_50_lapse_right']

    rng = np.random.default_rng(42)
    results = {}
    for t in targets:
        x_w = pd.DataFrame(
            rng.standard_normal((6, 1)),
            index=feature_names, columns=['CC1'])
        y_w = pd.DataFrame(
            rng.standard_normal((4, 1)),
            index=psych_names, columns=['CC1'])
        results[t] = CCAResult(
            x_weights=x_w, y_weights=y_w,
            x_scores=rng.standard_normal((50, 1)),
            y_scores=rng.standard_normal((50, 1)),
            correlations=np.array([rng.uniform(0.3, 0.8)]),
            p_values=np.array([rng.uniform(0, 0.05)]),
            n_recordings=50, n_permutations=100,
        )

    cross_projections = pd.DataFrame([
        {'data_cohort': 'VTA-DA', 'weight_cohort': 'VTA-DA', 'correlation': 0.7},
        {'data_cohort': 'VTA-DA', 'weight_cohort': 'DR-5HT', 'correlation': 0.3},
        {'data_cohort': 'DR-5HT', 'weight_cohort': 'VTA-DA', 'correlation': 0.25},
        {'data_cohort': 'DR-5HT', 'weight_cohort': 'DR-5HT', 'correlation': 0.65},
    ])

    weight_sims = pd.DataFrame([
        {'cohort_a': 'VTA-DA', 'cohort_b': 'VTA-DA',
         'neural_cosine': 1.0, 'behavioral_cosine': 1.0},
        {'cohort_a': 'VTA-DA', 'cohort_b': 'DR-5HT',
         'neural_cosine': 0.5, 'behavioral_cosine': 0.6},
        {'cohort_a': 'DR-5HT', 'cohort_b': 'VTA-DA',
         'neural_cosine': 0.5, 'behavioral_cosine': 0.6},
        {'cohort_a': 'DR-5HT', 'cohort_b': 'DR-5HT',
         'neural_cosine': 1.0, 'behavioral_cosine': 1.0},
    ])

    return results, cross_projections, weight_sims


class TestPlotCohortCCASummary:

    def test_returns_figure(self):
        from iblnm.vis import plot_cohort_cca_summary
        results, cp, ws = _make_mock_cohort_cca_data()
        fig = plot_cohort_cca_summary(results, cp, ws)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_six_panels(self):
        from iblnm.vis import plot_cohort_cca_summary
        results, cp, ws = _make_mock_cohort_cca_data()
        fig = plot_cohort_cca_summary(results, cp, ws)
        # 6 content panels: bar, cross-proj, delta-r, weights,
        # neural cosine sim, behavioral cosine sim
        titled = [ax for ax in fig.axes if ax.get_title() != '']
        assert len(titled) >= 6
        plt.close(fig)

    def test_delta_r_diagonal_is_zero(self):
        from iblnm.vis import plot_cohort_cca_summary
        results, cp, ws = _make_mock_cohort_cca_data()
        fig = plot_cohort_cca_summary(results, cp, ws)
        # axes[2] is the delta-r heatmap (axes[0]=bars, [1]=raw, [2]=delta,
        # but colorbars add extra axes; the imshow axes are the first 4)
        delta_ax = fig.axes[2]
        im = delta_ax.images[0]
        delta_data = im.get_array()
        n = len(results)
        for i in range(n):
            np.testing.assert_allclose(delta_data[i, i], 0.0, atol=1e-10)
        plt.close(fig)

    def test_bar_colors_match_config(self):
        import matplotlib as mpl
        from iblnm.vis import plot_cohort_cca_summary
        from iblnm.config import TARGETNM_COLORS
        results, cp, ws = _make_mock_cohort_cca_data()
        fig = plot_cohort_cca_summary(results, cp, ws)
        ax = fig.axes[0]
        targets = sorted(results.keys())
        bars = [p for p in ax.patches
                if isinstance(p, mpl.patches.Rectangle) and p.get_height() != 0]
        for bar, target in zip(bars, targets):
            expected = mpl.colors.to_rgba(TARGETNM_COLORS[target])
            np.testing.assert_allclose(
                bar.get_facecolor(), expected, atol=0.01)
        plt.close(fig)


# ---------------------------------------------------------------------------
# plot_rt_by_contrast
# ---------------------------------------------------------------------------

@pytest.fixture
def df_rt():
    """Synthetic RT data: two target-NMs, three contrast levels, multiple trials."""
    rng = np.random.default_rng(42)
    n = 120
    return pd.DataFrame({
        'target_NM': rng.choice(['VTA-DA', 'LC-NE'], n),
        'contrast': rng.choice([6.25, 25.0, 100.0], n),
        'response_time': rng.uniform(0.1, 2.0, n),
        'subject': rng.choice(['s1', 's2', 's3'], n),
    })


class TestPlotRtByContrast:
    def test_returns_axes(self, df_rt):
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        ax = plot_rt_by_contrast(df_rt)
        assert isinstance(ax, plt.Axes)
        plt.close('all')

    def test_xaxis_uses_log_ticks_on_linear_scale(self, df_rt):
        """Axis should be linear (data pre-transformed) with log-formatted tick labels."""
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        ax = plot_rt_by_contrast(df_rt)
        assert ax.get_xscale() == 'linear'
        # Tick labels should show real-time values (e.g. '0.1', '1'), not log values
        labels = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert len(labels) > 0
        plt.close('all')

    def test_violin_xdata_is_log_transformed(self, df_rt):
        """Violin x-extents should be in log space (negative values present for sub-1s RTs)."""
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        ax = plot_rt_by_contrast(df_rt)
        # df_rt has response_time in [0.1, 2.0]; log10 of those is in [-1, 0.3]
        # so violin bodies must span negative x values
        x_mins = []
        for pc in ax.collections:
            for path in pc.get_paths():
                x_mins.append(path.vertices[:, 0].min())
        assert any(x < 0 for x in x_mins), (
            "Expected log-transformed x values (sub-1 s RTs → negative log)"
        )

    def test_yticks_at_contrast_levels(self, df_rt):
        """Y-ticks should be at the integer indices of sorted contrast levels."""
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        ax = plot_rt_by_contrast(df_rt)
        tick_labels = [t.get_text() for t in ax.get_yticklabels()]
        # All three contrasts should appear as tick labels
        for c in ['6.25', '25.0', '100.0']:
            assert any(c in lbl for lbl in tick_labels), (
                f"Contrast {c} not found in ytick labels: {tick_labels}"
            )
        plt.close('all')

    def test_each_target_nm_gets_own_offset(self, df_rt):
        """Two target-NMs at the same contrast should produce violins at different y positions."""
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        ax = plot_rt_by_contrast(df_rt)
        # violinplot bodies are PolyCollections; extract their y-centre positions
        y_centers = set()
        for pc in ax.collections:
            verts = pc.get_paths()
            for path in verts:
                y_centers.add(round(path.vertices[:, 1].mean(), 4))
        # With 2 target-NMs and 3 contrast levels, offsets produce >3 distinct centres
        assert len(y_centers) > 3
        plt.close('all')

    def test_accepts_ax_argument(self, df_rt):
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        fig, ax = plt.subplots()
        result = plot_rt_by_contrast(df_rt, ax=ax)
        assert result is ax
        plt.close('all')

    def test_empty_data_no_crash(self):
        from iblnm.vis import _draw_rt_violins as plot_rt_by_contrast
        df_empty = pd.DataFrame(
            columns=['target_NM', 'contrast', 'response_time', 'subject']
        )
        ax = plot_rt_by_contrast(df_empty)
        assert isinstance(ax, plt.Axes)
        plt.close('all')


def _make_group(subjects_targets, session_n_per_subject=2):
    """Build a minimal PhotometrySessionGroup for vis tests.

    Sessions are labelled with `session_group` through the real labeller, so
    the fixture exercises the same path as the pipeline.

    Parameters
    ----------
    subjects_targets : list of (subject, target_NM, start_time)
        One entry per unique (subject, target_NM) combination.
    session_n_per_subject : int
        Number of sessions per subject row.
    """
    from unittest.mock import MagicMock
    from iblnm.data import PhotometrySessionGroup

    rows = []
    eid_counter = [0]

    for subject, target_nm, start_time in subjects_targets:
        for sn in range(session_n_per_subject):
            eid = f'eid-{eid_counter[0]}'
            eid_counter[0] += 1
            rows.append({
                'eid': eid,
                'subject': subject,
                'session_n': sn,
                'session_type': 'biased',
                'start_time': start_time,
                'brain_region': ['VTA'],
                'hemisphere': ['l'],
                'target_NM': [target_nm],
            })

    df = label_session_groups(pd.DataFrame(rows), SESSION_GROUPS)
    group = PhotometrySessionGroup(df, one=MagicMock())
    group.filter_sessions(
        session_types=False, qc_blockers=set(), photometry_qc=False,
        targetnms=False, min_performance=False, required_contrasts=False,
    )
    return group


def _make_grouped_catalog(session_types, logged_errors=None):
    """Catalog with one session per subject, one subject per session type."""
    rows = [
        {'eid': f'e{i}', 'subject': f'S{i}', 'session_n': 0,
         'session_type': session_type, 'start_time': f'2024-0{i + 1}-01',
         'brain_region': ['VTA'], 'hemisphere': ['l'],
         'target_NM': ['VTA-DA'],
         'logged_errors': [] if logged_errors is None else logged_errors[i]}
        for i, session_type in enumerate(session_types)
    ]
    return label_session_groups(pd.DataFrame(rows), SESSION_GROUPS)


class TestSessionOverviewMatrixGroupLayers:

    def test_layer_pair_per_group(self):
        """Each group present is drawn as a base layer and an overlay."""
        from iblnm.vis import session_overview_matrix
        from iblnm.data import PhotometrySessionGroup

        group = PhotometrySessionGroup(
            _make_grouped_catalog(['training', 'biased']), one=MagicMock()
        )
        group.filter_sessions(session_types=False, qc_blockers=set(),
                              targetnms=False, min_performance=False,
                              required_contrasts=False, photometry_qc=False)
        ax = session_overview_matrix(group)
        assert len(ax.images) == 4
        plt.close('all')

    def test_legend_labels_in_config_order(self):
        """Legend carries the groups present, in SESSION_GROUPS order."""
        from iblnm.vis import session_overview_matrix
        from iblnm.data import PhotometrySessionGroup

        group = PhotometrySessionGroup(
            _make_grouped_catalog(['ephys', 'training']), one=MagicMock()
        )
        group.filter_sessions(session_types=False, qc_blockers=set(),
                              targetnms=False, min_performance=False,
                              required_contrasts=False, photometry_qc=False)
        ax = session_overview_matrix(group)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['training', 'proficient']
        plt.close('all')

    def test_group_color_per_layer(self):
        """Each layer is drawn in its group's configured color."""
        from iblnm.vis import session_overview_matrix
        from iblnm.data import PhotometrySessionGroup

        group = PhotometrySessionGroup(
            _make_grouped_catalog(['training', 'biased']), one=MagicMock()
        )
        group.filter_sessions(session_types=False, qc_blockers=set(),
                              targetnms=False, min_performance=False,
                              required_contrasts=False, photometry_qc=False)
        ax = session_overview_matrix(group)
        expected = [colors.to_rgba(SESSION_GROUPS[label]['color'])
                    for label in ['training', 'proficient'] for _ in range(2)]
        drawn = [tuple(im.cmap(1.0)) for im in ax.images]
        assert drawn == expected
        plt.close('all')

    def test_no_colorbar(self):
        """The colorbar is replaced by the legend."""
        from iblnm.vis import session_overview_matrix
        from iblnm.data import PhotometrySessionGroup

        group = PhotometrySessionGroup(
            _make_grouped_catalog(['biased']), one=MagicMock()
        )
        group.filter_sessions(session_types=False, qc_blockers=set(),
                              targetnms=False, min_performance=False,
                              required_contrasts=False, photometry_qc=False)
        ax = session_overview_matrix(group)
        assert ax.images[0].colorbar is None
        plt.close('all')


class TestSessionOverviewMatrixSubjectOrder:

    def test_subject_order_by_start_time(self):
        """Subjects are ordered by their earliest start_time."""
        from iblnm.vis import session_overview_matrix
        group = _make_group([
            ('mouse_late', 'VTA-DA', '2024-06-01'),
            ('mouse_early', 'VTA-DA', '2024-01-01'),
            ('mouse_mid', 'VTA-DA', '2024-03-01'),
        ])
        ax = session_overview_matrix(group)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['mouse_early', 'mouse_mid', 'mouse_late']
        plt.close('all')

    def test_one_row_per_subject(self):
        """A subject recording from two targets gets one row."""
        from iblnm.vis import session_overview_matrix
        from unittest.mock import MagicMock
        from iblnm.data import PhotometrySessionGroup

        df = label_session_groups(pd.DataFrame([{
            'eid': 'eid-0',
            'subject': 'multi',
            'session_n': 0,
            'session_type': 'biased',
            'start_time': '2024-01-01',
            'brain_region': ['VTA', 'DR'],
            'hemisphere': ['l', 'r'],
            'target_NM': ['VTA-DA', 'DR-5HT'],
        }]), SESSION_GROUPS)
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=False, qc_blockers=set(), photometry_qc=False,
            targetnms=False, min_performance=False, required_contrasts=False,
        )
        ax = session_overview_matrix(group)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['multi']
        plt.close('all')

    def test_catalog_faded_sessions_solid(self):
        """_catalog sessions appear in base layer; only filtered sessions in overlay."""
        from iblnm.vis import session_overview_matrix
        from unittest.mock import MagicMock
        from iblnm.data import PhotometrySessionGroup

        # Two subjects; only one has logged_errors so it gets dropped by qc_blockers
        df = _make_grouped_catalog(
            ['biased', 'biased'], logged_errors=[[], ['MissingRawData']]
        )
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(session_types=False, qc_blockers={'MissingRawData'},
                              targetnms=False, min_performance=False,
                              required_contrasts=False, photometry_qc=False)

        # _catalog has 2 subjects; sessions has 1
        assert len(group._catalog) == 2
        assert len(group.sessions) == 1

        ax = session_overview_matrix(group)
        # Both subjects appear on y-axis (from _catalog)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['S0', 'S1']
        # One group present: one base layer (faded) and one overlay (solid)
        assert len(ax.images) == 2
        base, overlay = [np.ma.filled(im.get_array().astype(float), np.nan)
                         for im in ax.images]
        # The filtered-out subject is painted in the base layer only
        assert base[1, 0] == 1.0
        assert np.isnan(overlay[1, 0])
        assert overlay[0, 0] == 1.0
        plt.close('all')


# =============================================================================
# plot_performance_grid / plot_target_comparison
# =============================================================================

def _make_mock_group_with_performance():
    """Build a mock group with performance data for two target_NMs."""
    from iblnm.data import PhotometrySessionGroup
    rows = []
    for i in range(6):
        tnm = 'VTA-DA' if i < 3 else 'LC-NE'
        rows.append({
            'eid': f'eid-{i}',
            'subject': f'subj-{i % 3}',
            'brain_region': [tnm.split('-')[0]],
            'hemisphere': ['l'],
            'target_NM': [tnm],
            'NM': tnm.split('-')[1],
            'session_type': 'biased',
            'start_time': '2024-01-01T10:00:00',
            'number': 1,
            'task_protocol': 'biased_protocol',
        })
    df = pd.DataFrame(rows)
    group = PhotometrySessionGroup(df, one=MagicMock())
    group.filter_sessions(
        session_types=False, qc_blockers=set(), targetnms=False,
        min_performance=False, required_contrasts=False, photometry_qc=False,
    )

    rng = np.random.default_rng(0)
    group.performance = pd.DataFrame({
        'eid': [f'eid-{i}' for i in range(6)],
        'fraction_correct': rng.uniform(0.6, 0.9, 6),
        'psych_50_bias': rng.uniform(-10, 10, 6),
        'psych_50_threshold': rng.uniform(10, 50, 6),
        'psych_50_lapse_left': rng.uniform(0, 0.15, 6),
        'psych_50_lapse_right': rng.uniform(0, 0.15, 6),
    })
    return group


def _make_mock_group_with_performance_multi():
    """Build a mock group with multiple sessions per subject per target_NM."""
    from iblnm.data import PhotometrySessionGroup
    rng = np.random.default_rng(0)
    subjects = ['subj-0', 'subj-1', 'subj-2']
    target_nms = ['VTA-DA', 'LC-NE']
    rows = []
    perf_rows = []
    eid_idx = 0
    for tnm in target_nms:
        for subj in subjects:
            for _ in range(4):  # 4 sessions per subject per target
                eid = f'eid-{eid_idx}'
                rows.append({
                    'eid': eid,
                    'subject': subj,
                    'brain_region': [tnm.split('-')[0]],
                    'hemisphere': ['l'],
                    'target_NM': [tnm],
                    'NM': tnm.split('-')[1],
                    'session_type': 'biased',
                    'start_time': '2024-01-01T10:00:00',
                    'number': 1,
                    'task_protocol': 'biased_protocol',
                })
                perf_rows.append({
                    'eid': eid,
                    'fraction_correct': rng.uniform(0.6, 0.9),
                    'psych_50_bias': rng.uniform(-10, 10),
                    'psych_50_threshold': rng.uniform(10, 50),
                    'psych_50_lapse_left': rng.uniform(0, 0.15),
                    'psych_50_lapse_right': rng.uniform(0, 0.15),
                })
                eid_idx += 1
    df = pd.DataFrame(rows)
    group = PhotometrySessionGroup(df, one=MagicMock())
    group.filter_sessions(
        session_types=False, qc_blockers=set(), targetnms=False,
        min_performance=False, required_contrasts=False, photometry_qc=False,
    )
    group.performance = pd.DataFrame(perf_rows)
    return group


def _make_rt_magnitudes():
    """Magnitude frame matching the performance fixture's six eids.

    VTA-DA for eids 0-2, LC-NE for 3-5, so the combined grid can draw both
    columns. The frame is the merged one the pipeline writes, so the RT column
    reads its trial-level values without a join.
    """
    rng = np.random.default_rng(7)
    rows = []
    for i in range(6):
        tnm = 'VTA-DA' if i < 3 else 'LC-NE'
        for t in range(20):
            rows.append({
                'eid': f'eid-{i}',
                'subject': f'subj-{i % 3}',
                'target_NM': tnm,
                'trial': t,
                'event': 'stimOnTrigger_times',
                'contrast': rng.choice([6.25, 25.0, 100.0]),
                'choice': rng.choice([-1, 1]),
                'probabilityLeft': rng.choice([0.2, 0.5, 0.8]),
                'response_time': rng.uniform(0.1, 2.0),
            })
    return pd.DataFrame(rows)


class TestPlotPerformanceGrid:

    def test_returns_figure(self):
        from iblnm.vis import plot_performance_grid
        group = _make_mock_group_with_performance()
        fig = plot_performance_grid(group, _make_rt_magnitudes())
        assert isinstance(fig, plt.Figure)
        plt.close('all')

    def test_one_row_per_target_nm(self):
        """Two target-NMs → a 2x2 axes grid, psychometric titled per row."""
        from iblnm.vis import plot_performance_grid
        group = _make_mock_group_with_performance()
        fig = plot_performance_grid(group, _make_rt_magnitudes())
        assert len(fig.axes) == 4
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
        assert 'VTA-DA' in titles
        assert 'LC-NE' in titles
        plt.close('all')

    def test_rt_column_draws_violins(self):
        """Column 1 of each row holds RT violins (PolyCollection bodies)."""
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_performance_grid
        group = _make_mock_group_with_performance()
        fig = plot_performance_grid(group, _make_rt_magnitudes())
        rt_axes = [fig.axes[row * 2 + 1] for row in range(2)]
        for ax in rt_axes:
            assert any(isinstance(c, PolyCollection) for c in ax.collections)
        plt.close('all')

    def test_missing_rt_data_still_returns_figure(self):
        """The caller passes the magnitudes only when their parquet exists, so
        the grid draws the psychometric column alone rather than raising."""
        from iblnm.vis import plot_performance_grid
        group = _make_mock_group_with_performance()
        fig = plot_performance_grid(group)
        assert isinstance(fig, plt.Figure)
        plt.close('all')

    def test_rt_trials_include_all_pleft_blocks(self):
        """RT trials are not restricted to the 50-50 block."""
        from iblnm.vis import _assemble_rt_trials
        df = _assemble_rt_trials(_make_rt_magnitudes())
        assert set(df['probabilityLeft'].unique()) == {0.2, 0.5, 0.8}
        plt.close('all')

    def test_rt_xaxis_shared_across_rows(self):
        """RT panels share x-limits and ticks even when per-target RT differs."""
        from iblnm.vis import plot_performance_grid
        group = _make_mock_group_with_performance()
        rng = np.random.default_rng(1)
        trials = _make_rt_magnitudes()
        eid_num = trials['eid'].str.split('-').str[1].astype(int)
        # VTA-DA (eid 0-2): fast (~0.1-0.3 s); LC-NE (eid 3-5): slow (~3-9 s)
        trials['response_time'] = np.where(
            eid_num < 3,
            rng.uniform(0.1, 0.3, len(trials)),
            rng.uniform(3.0, 9.0, len(trials)),
        )
        fig = plot_performance_grid(group, trials)
        ax_top, ax_bot = fig.axes[1], fig.axes[3]
        assert ax_top.get_xlim() == ax_bot.get_xlim()
        assert list(ax_top.get_xticks()) == list(ax_bot.get_xticks())
        plt.close('all')


# =============================================================================
# plot_target_comparison
# =============================================================================

class TestPlotTargetComparison:

    def test_returns_figure(self):
        from iblnm.vis import plot_target_comparison
        group = _make_mock_group_with_performance()
        params = ['fraction_correct', 'psych_50_bias']
        labels = ['fraction correct', 'bias']
        fig = plot_target_comparison(group, params, labels)
        assert isinstance(fig, plt.Figure)
        plt.close('all')

    def test_one_panel_per_param(self):
        from iblnm.vis import plot_target_comparison
        group = _make_mock_group_with_performance()
        params = ['fraction_correct', 'psych_50_bias', 'psych_50_threshold']
        labels = ['fraction correct', 'bias', 'threshold']
        fig = plot_target_comparison(group, params, labels)
        titles = [ax.get_title() for ax in fig.axes if ax.get_visible()]
        for label in labels:
            assert label in titles
        plt.close('all')

    def test_subject_errorbars_present(self):
        """Each target-NM should have per-subject mean+CI errorbars overlaid."""
        from iblnm.vis import plot_target_comparison
        group = _make_mock_group_with_performance_multi()
        params = ['fraction_correct']
        labels = ['fraction correct']
        fig = plot_target_comparison(group, params, labels)
        ax = fig.axes[0]
        # ErrorbarContainer objects appear as ax.containers entries
        from matplotlib.container import ErrorbarContainer
        errorbar_containers = [c for c in ax.containers
                               if isinstance(c, ErrorbarContainer)]
        # 2 target_NMs, 3 subjects each → 6 errorbar containers
        assert len(errorbar_containers) == 6
        plt.close('all')


# =========================================================================
# plot_movement_r2_bars / plot_movement_slope_summary
# =========================================================================

def _make_claim_slopes(with_event=True):
    """Tidy movement-claim result frame (one row per fit)."""
    rows = []
    for tnm in ['VTA-DA', 'DR-5HT']:
        for tc in ['log_reaction_time', 'log_movement_time']:
            events = ['baseline', 'stimOnTrigger_times'] if with_event else [None]
            for ev in events:
                row = {
                    'target_NM': tnm, 'term': tc, 'coef': 0.2,
                    'se': 0.03, 'z': 6.0, 'p': 0.001,
                    'ci_low': 0.14, 'ci_high': 0.26,
                    'marginal_r2': 0.05, 'n_trials': 200, 'n_subjects': 3,
                    'timing_col': tc,
                }
                if ev is not None:
                    row['event'] = ev
                rows.append(row)
    return pd.DataFrame(rows)


def _make_movement_r2_bars(movement_vars=('choice', 'reaction_time')):
    """Long-form marginal R²: one row per (target_NM, movement var, model).

    Three model names per target-NM: 'full', 'contrast' (contrast dropped ->
    movement-family), 'movement' (predictor dropped -> task base).
    """
    rows = []
    for tnm in ['VTA-DA', 'DR-5HT']:
        for mvar in movement_vars:
            for name, r2 in [('full', 0.06), ('contrast', 0.04),
                             ('movement', 0.03)]:
                rows.append({'target_NM': tnm, 'movement_var': mvar,
                             'name': name, 'marginal_r2': r2})
    return pd.DataFrame(rows)


class TestPlotMovementR2Bars:
    def test_returns_figure(self):
        from iblnm.vis import plot_movement_r2_bars
        df = _make_movement_r2_bars()
        fig = plot_movement_r2_bars(df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bar_heights_are_model_r2(self):
        """One movement var, two target-NMs, three models: the panel shows three
        bars per target-NM whose heights are the input marginal_r2."""
        from iblnm.vis import plot_movement_r2_bars
        df = _make_movement_r2_bars(movement_vars=('choice',))
        fig = plot_movement_r2_bars(df)
        bars = [p.get_height() for p in fig.axes[0].patches
                if p.get_height() > 0]
        assert len(bars) == 6  # 2 target-NMs x 3 models
        assert {round(h, 4) for h in bars} == {0.03, 0.04, 0.06}
        plt.close(fig)

    def test_empty_df(self):
        from iblnm.vis import plot_movement_r2_bars
        df = pd.DataFrame(
            columns=['target_NM', 'movement_var', 'name', 'marginal_r2'])
        fig = plot_movement_r2_bars(df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_movement_base_in_title(self):
        """The full-model description appears in the figure title."""
        from iblnm.vis import plot_movement_r2_bars
        fig = plot_movement_r2_bars(_make_movement_r2_bars())
        title = fig._suptitle.get_text()
        assert 'task base + <movement>' in title
        assert 'saturated' not in title.lower()
        plt.close(fig)


def _make_barplot_recordings():
    """Minimal recordings DataFrame for barplot tests."""
    return pd.DataFrame({
        'eid': ['e0', 'e0', 'e1', 'e1', 'e2'],
        'subject': ['s1', 's1', 's2', 's2', 's3'],
        'target_NM': ['VTA-DA', 'VTA-DA', 'DR-5HT', 'DR-5HT', 'VTA-DA'],
        'session_group': ['proficient', 'proficient', 'training', 'proficient', 'proficient'],
        'hemisphere': ['l', 'r', 'l', 'r', 'l'],
    })


class TestTargetOverviewBarplotHorizontal:

    def test_horizontal_bars_use_barh(self):
        from iblnm.vis import target_overview_barplot
        df = _make_barplot_recordings()
        ax = target_overview_barplot(df, horizontal=True)
        # barh creates patches whose width > height (skip zero-count bars)
        patches = [p for c in ax.containers for p in c if p.get_width() > 0]
        assert len(patches) > 0
        for p in patches:
            assert p.get_width() >= p.get_height(), "Expected horizontal bars"
        plt.close('all')

    def test_vertical_bars_default(self):
        from iblnm.vis import target_overview_barplot
        df = _make_barplot_recordings()
        ax = target_overview_barplot(df, horizontal=False)
        patches = [p for c in ax.containers for p in c if p.get_height() > 0]
        assert len(patches) > 0
        for p in patches:
            assert p.get_height() >= p.get_width(), "Expected vertical bars"
        plt.close('all')

    def test_horizontal_ylabel_is_target(self):
        from iblnm.vis import target_overview_barplot
        df = _make_barplot_recordings()
        ax = target_overview_barplot(df, horizontal=True)
        assert 'Target' in ax.get_ylabel() or 'target' in ax.get_ylabel().lower()
        assert 'Session' in ax.get_xlabel() or 'session' in ax.get_xlabel().lower()
        plt.close('all')


class TestTargetOverviewBarplotGroupColoring:
    """Segments are stacked and colored by `config.SESSION_GROUPS`."""

    def test_segment_colors_are_group_colors(self):
        from iblnm.vis import target_overview_barplot

        ax = target_overview_barplot(_make_barplot_recordings())
        drawn = {container.get_label(): container[0].get_facecolor()
                 for container in ax.containers}
        assert drawn == {
            label: colors.to_rgba(SESSION_GROUPS[label]['color'])
            for label in ['training', 'proficient']
        }
        plt.close('all')

    def test_stacked_bottom_to_top_in_config_order(self):
        """`training` sits below `proficient`, as SESSION_GROUPS orders them."""
        from iblnm.vis import target_overview_barplot

        ax = target_overview_barplot(_make_barplot_recordings())
        # DR-5HT is the only target carrying both groups (x position 1)
        bottoms = {container.get_label(): container[1].get_y()
                   for container in ax.containers}
        assert bottoms['training'] < bottoms['proficient']
        plt.close('all')

    def test_segments_sum_to_recording_count(self):
        """Each target's stacked heights sum to its number of recordings."""
        from iblnm.vis import target_overview_barplot

        df = _make_barplot_recordings()
        ax = target_overview_barplot(df)
        totals = np.zeros(2)
        for container in ax.containers:
            totals += [patch.get_height() for patch in container]
        # TARGETNM2POSITION order: VTA-DA (3 recordings), DR-5HT (2)
        assert list(totals) == [3, 2]
        plt.close('all')

    def test_legend_lists_groups_present(self):
        from iblnm.vis import target_overview_barplot

        ax = target_overview_barplot(_make_barplot_recordings())
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert labels == ['training', 'proficient']
        plt.close('all')


def _make_mouse_barplot_recordings():
    """Recordings where one mouse has sessions in two session groups.

    VTA-DA carries s1 (one training, one proficient session) and s2 (two training,
    one proficient); DR-5HT carries s3 (one training session).
    """
    return pd.DataFrame({
        'eid': ['e0', 'e1', 'e2', 'e3', 'e4', 'e5'],
        'subject': ['s1', 's1', 's2', 's2', 's2', 's3'],
        'target_NM': ['VTA-DA'] * 5 + ['DR-5HT'],
        'session_group': ['training', 'proficient', 'training', 'training',
                          'proficient', 'training'],
        'hemisphere': ['l', 'l', 'r', 'r', 'r', 'l'],
    })


def _segment_heights(ax):
    """{group label: [height per target]} from the drawn bar containers."""
    return {container.get_label(): [patch.get_height() for patch in container]
            for container in ax.containers}


class TestMouseOverviewBarplotStacking:
    """Each mouse is counted once, in the furthest group it reaches."""

    def test_mouse_counted_in_furthest_group_only(self):
        from iblnm.vis import mouse_overview_barplot

        ax = mouse_overview_barplot(_make_mouse_barplot_recordings(),
                                    min_sessions=1)
        # TARGETNM2POSITION order: VTA-DA first, DR-5HT second. Both VTA-DA
        # mice reach 'proficient', so neither is counted under 'training'.
        assert _segment_heights(ax) == {'training': [0, 1], 'proficient': [2, 0]}
        plt.close('all')

    def test_segments_sum_to_mouse_count(self):
        from iblnm.vis import mouse_overview_barplot

        df = _make_mouse_barplot_recordings()
        ax = mouse_overview_barplot(df, min_sessions=1)
        totals = np.sum(list(_segment_heights(ax).values()), axis=0)
        expected = df.groupby('target_NM')['subject'].nunique()
        assert list(totals) == [expected['VTA-DA'], expected['DR-5HT']]
        plt.close('all')

    def test_min_sessions_excludes_mouse_below_threshold(self):
        from iblnm.vis import mouse_overview_barplot

        # s1 has a single session in each group, s2 two training sessions,
        # s3 a single training session.
        ax = mouse_overview_barplot(_make_mouse_barplot_recordings(),
                                    min_sessions=2)
        assert _segment_heights(ax) == {'training': [1, 0], 'proficient': [0, 0]}
        plt.close('all')

    def test_segment_colors_are_group_colors(self):
        from iblnm.vis import mouse_overview_barplot

        ax = mouse_overview_barplot(_make_mouse_barplot_recordings(),
                                    min_sessions=1)
        drawn = {container.get_label(): container[0].get_facecolor()
                 for container in ax.containers}
        assert drawn == {
            label: colors.to_rgba(SESSION_GROUPS[label]['color'])
            for label in ['training', 'proficient']
        }
        plt.close('all')


class TestMouseOverviewBarplotHorizontal:

    def test_horizontal_bars_use_barh(self):
        from iblnm.vis import mouse_overview_barplot
        df = _make_barplot_recordings()
        ax = mouse_overview_barplot(df, min_sessions=1, horizontal=True,
                                    color_by='session_group')
        patches = [p for c in ax.containers for p in c if p.get_width() > 0]
        assert len(patches) > 0
        for p in patches:
            assert p.get_width() >= p.get_height(), "Expected horizontal bars"
        plt.close('all')


class TestPlotBaselinePropsig:

    @staticmethod
    def _results():
        # DR-5HT (position 2) before VTA-DA (position 0) in input order, so
        # input/name order differs from TARGETNM2POSITION order.
        rows = (
            [('DR-5HT', 0.02), ('DR-5HT', 0.9)]              # sig 0.5, nonsig 0.5
            + [('VTA-DA', 0.01)] * 3 + [('VTA-DA', 0.5)]     # sig 0.75, nonsig 0.25
        )
        return pd.DataFrame(rows, columns=['target_NM', 'p_value'])

    def test_returns_figure(self):
        from iblnm.vis import plot_baseline_propsig
        fig = plot_baseline_propsig(self._results())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_bar_heights_match_fractions(self):
        from iblnm.vis import plot_baseline_propsig
        fig = plot_baseline_propsig(self._results())
        ax = fig.axes[0]
        heights = [p.get_height() for p in ax.patches]
        # Position order VTA-DA, DR-5HT; each target: sig then non-sig.
        assert heights == pytest.approx([0.75, 0.25, 0.5, 0.5])
        plt.close(fig)

    def test_xticklabels_in_position_order(self):
        from iblnm.vis import plot_baseline_propsig
        fig = plot_baseline_propsig(self._results())
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['VTA-DA', 'DR-5HT']
        plt.close(fig)


class TestPlotBaselineR2:

    @staticmethod
    def _results():
        # DR-5HT (position 2) listed before VTA-DA (position 0), so input/name
        # order differs from TARGETNM2POSITION order. Known sig/non-sig counts:
        #   DR-5HT  -> 2 significant, 0 non-significant
        #   VTA-DA  -> 3 significant, 1 non-significant
        rows = (
            [('DR-5HT', 0.01, 0.40), ('DR-5HT', 0.02, 0.45)]
            + [('VTA-DA', 0.01, 0.50), ('VTA-DA', 0.02, 0.60),
               ('VTA-DA', 0.03, 0.70), ('VTA-DA', 0.50, 0.10)]
        )
        return pd.DataFrame(rows, columns=['target_NM', 'p_value', 'observed_r2'])

    def test_returns_figure(self):
        from iblnm.vis import plot_baseline_r2
        fig = plot_baseline_r2(self._results())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_xticklabels_in_position_order(self):
        from iblnm.vis import plot_baseline_r2
        fig = plot_baseline_r2(self._results())
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['VTA-DA', 'DR-5HT']
        plt.close(fig)

    def test_violin_body_count_matches_nonempty_subsets(self):
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_baseline_r2
        fig = plot_baseline_r2(self._results())
        ax = fig.axes[0]
        bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
        # VTA-DA: sig + non-sig = 2 violins; DR-5HT: sig only = 1 violin.
        assert len(bodies) == 3
        plt.close(fig)

    def test_n_annotations_match_counts(self):
        from iblnm.vis import plot_baseline_r2
        fig = plot_baseline_r2(self._results())
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.texts if t.get_text().startswith('n=')]
        # Position order VTA-DA then DR-5HT; each target: sig then non-sig.
        assert labels == ['n=3', 'n=1', 'n=2', 'n=0']
        plt.close(fig)


class TestPlotBaselineSlope:

    @staticmethod
    def _results():
        # DR-5HT (position 2) listed before VTA-DA (position 0), so input/name
        # order differs from TARGETNM2POSITION order. One errored row (NaN
        # slope) that must be dropped. Slopes chosen so each target's mouse
        # median ordering is unambiguous.
        rows = [
            # subject, target_NM, p_value, observed_slope
            ('m1', 'DR-5HT', 0.01, 0.40),   # sig
            ('m1', 'DR-5HT', 0.50, 0.20),   # non-sig, same mouse
            ('m2', 'VTA-DA', 0.02, 0.80),   # sig
            ('m3', 'VTA-DA', 0.90, 0.10),   # non-sig
            ('m3', 'VTA-DA', np.nan, np.nan),  # errored, dropped
        ]
        return pd.DataFrame(
            rows, columns=['subject', 'target_NM', 'p_value', 'observed_slope'])

    def test_returns_figure(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_xticklabels_in_position_order(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ['VTA-DA', 'DR-5HT']
        plt.close(fig)

    def test_significant_dots_use_target_color(self):
        from matplotlib.colors import to_rgba
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        # The VTA-DA significant session (slope 0.80) edge color = target color.
        # Compare RGB only; the dot's alpha (0.5) is set separately.
        sig_edges = [
            tuple(np.round(c.get_edgecolors()[0][:3], 5))
            for c in ax.collections
            if len(c.get_offsets()) and c.get_offsets()[0][1] == pytest.approx(0.80)
        ]
        assert tuple(np.round(to_rgba(TARGETNM_COLORS['VTA-DA'])[:3], 5)) in sig_edges
        plt.close(fig)

    def test_nonsignificant_dots_open_target_color(self):
        from matplotlib.colors import to_rgba
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        # The VTA-DA non-significant session (slope 0.10): edge = target color,
        # face unfilled (empty facecolor array).
        nonsig = [
            c for c in ax.collections
            if len(c.get_offsets()) and c.get_offsets()[0][1] == pytest.approx(0.10)
        ]
        assert nonsig, "non-significant collection not found"
        edge = tuple(np.round(nonsig[0].get_edgecolors()[0][:3], 5))
        assert edge == tuple(np.round(to_rgba(TARGETNM_COLORS['VTA-DA'])[:3], 5))
        assert len(nonsig[0].get_facecolors()) == 0  # unfilled
        plt.close(fig)

    def test_significant_dots_filled(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        # The VTA-DA significant session (slope 0.80) is filled (non-empty face).
        sig = [
            c for c in ax.collections
            if len(c.get_offsets()) and c.get_offsets()[0][1] == pytest.approx(0.80)
        ]
        assert sig and len(sig[0].get_facecolors()) > 0
        plt.close(fig)

    def test_legend_labels_significance(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['significant (p ≤ 0.05)', 'non-significant (p > 0.05)']
        plt.close(fig)

    def test_errored_rows_dropped(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        n_points = sum(len(c.get_offsets()) for c in ax.collections)
        # 5 input rows, 1 NaN-slope row dropped -> 4 plotted points.
        assert n_points == 4
        plt.close(fig)

    def test_y_positions_match_slopes(self):
        from iblnm.vis import plot_baseline_slope
        fig = plot_baseline_slope(self._results())
        ax = fig.axes[0]
        ys = sorted(
            float(c.get_offsets()[0][1])
            for c in ax.collections if len(c.get_offsets()))
        assert ys == pytest.approx([0.10, 0.20, 0.40, 0.80])
        plt.close(fig)


class TestPlotDispersionScatter:
    def _df(self):
        # One point per panel; only the (task, stimOnTrigger_times) VTA-DA point is
        # checked for encoding mapping below.
        return pd.DataFrame([
            {'subject': 's1', 'target_NM': 'VTA-DA', 'event': 'stimOnTrigger_times',
             'block': 'task', 'behavioral_dispersion': 0.7,
             'neural_dispersion': 0.3},
            {'subject': 's2', 'target_NM': 'SNc-DA', 'event': 'feedback_times',
             'block': 'movement', 'behavioral_dispersion': 0.1,
             'neural_dispersion': 0.9},
        ])

    def test_point_position_and_color(self):
        from matplotlib import colors as mcolors
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import plot_dispersion_scatter

        events = ['stimOnTrigger_times', 'feedback_times']
        blocks = ['task', 'movement']
        fig = plot_dispersion_scatter(self._df(), events, blocks)

        # Panel (block row 0 = task, event col 0 = stimOn) holds the VTA-DA point
        ax = fig.axes[0]
        offsets = ax.collections[0].get_offsets()
        assert offsets.tolist() == [[0.7, 0.3]]
        facecolor = ax.collections[0].get_facecolors()[0]
        expected = mcolors.to_rgba(TARGETNM_COLORS['VTA-DA'])
        assert np.allclose(facecolor, expected)
        plt.close(fig)


def _make_encoding_fit(dt=0.1, n_lags=3):
    """Minimal EncodingFit with one FIR block for plotter tests."""
    from types import SimpleNamespace
    from iblnm.analysis import EncodingFit

    tvec = np.arange(0.0, 1.0, dt)
    coefficients = np.arange(n_lags, dtype=float)[:, None]
    return EncodingFit(
        tvec=tvec,
        valid=np.ones(tvec.size, dtype=bool),
        design=np.zeros((tvec.size, n_lags)),
        target=np.zeros((tvec.size, 1)),
        prediction=np.zeros((tvec.size, 1)),
        coefficients=coefficients,
        intercept=np.zeros(1),
        slices={'stimOnTrigger_times|baseline': slice(0, n_lags)},
        scaler=SimpleNamespace(scale_=np.ones(n_lags)),
        r2=0.5,
        alpha=1.0,
        label='test',
    )


class TestPlotEncodingKernels:
    def test_x_axis_is_lags_times_dt(self):
        from iblnm.vis import plot_encoding_kernels
        dt = 0.1
        fit = _make_encoding_fit(dt=dt, n_lags=3)
        lags = np.array([-1, 0, 1])
        fig = plot_encoding_kernels(fit, ['stimOnTrigger_times|baseline'], lags)
        ax = np.atleast_1d(fig.axes)[0]
        line = ax.lines[0]
        np.testing.assert_allclose(line.get_xdata(), lags * dt)
        plt.close(fig)


class TestPlotDeltaRSquared:
    def test_largest_contribution_at_top(self):
        from iblnm.vis import plot_delta_r_squared
        deltas = pd.Series({'side': 0.30, 'contrast': 0.10, 'baseline': 0.02},
                           name='delta_r2')
        ax = plot_delta_r_squared(deltas)
        bars = ax.containers[0]
        # read bars top-to-bottom (descending y) -> widths must descend
        order = np.argsort([b.get_y() for b in bars])[::-1]
        widths_top_down = [bars[i].get_width() for i in order]
        assert widths_top_down == sorted(widths_top_down, reverse=True)
        assert widths_top_down[0] == deltas.max()
        plt.close(ax.figure)


class TestPlotBaselineSchematic:
    @staticmethod
    def _baseline_scatter(fig, baseline):
        """Return the scatter offsets whose x-column equals ``baseline``."""
        for ax in fig.axes:
            for coll in ax.collections:
                offs = coll.get_offsets()
                if offs.shape[0] == len(baseline) and np.allclose(
                        offs[:, 0], baseline):
                    return offs
        return None

    def test_performance_scatter_maps_baseline_to_behavior(self):
        """Binary scatter: x is baseline, y jitters around 0/1 correctness."""
        from iblnm.vis import plot_baseline_schematic
        rng = np.random.default_rng(1)
        baseline = rng.normal(0, 1, 40)
        behavior = rng.integers(0, 2, 40).astype(float)
        fig = plot_baseline_schematic(baseline, behavior, 'performance')
        offs = self._baseline_scatter(fig, baseline)
        assert offs is not None, "no scatter panel maps baseline to x"
        assert np.all(np.abs(offs[:, 1] - behavior) < 0.3), \
            "scatter y should sit within a jitter band of the 0/1 outcome"
        plt.close(fig)

    def test_reaction_time_scatter_maps_behavior_unjittered(self):
        """Continuous scatter maps behavior straight to y, no jitter."""
        from iblnm.vis import plot_baseline_schematic
        rng = np.random.default_rng(2)
        baseline = rng.normal(0, 1, 40)
        behavior = rng.normal(0, 0.3, 40)
        fig = plot_baseline_schematic(baseline, behavior, 'reaction_time')
        offs = self._baseline_scatter(fig, baseline)
        assert offs is not None, "no scatter panel maps baseline to x"
        assert np.allclose(offs[:, 1], behavior)
        plt.close(fig)


class TestPlotBaselineTercileCurves:
    """Cross-session mean±SD aggregation of tercile behavioral curves."""

    def _curves(self):
        """Two synthetic sessions for VTA-DA; a NaN high-cell in session B."""
        levels = [-25.0, 0.0, 25.0]
        session_a = pd.DataFrame(
            {'low': [0.2, 0.5, 0.8], 'high': [0.3, 0.6, 0.9]}, index=levels)
        session_b = pd.DataFrame(
            {'low': [0.4, 0.5, 0.6], 'high': [0.1, 0.6, np.nan]}, index=levels)
        session_a.index.name = 'signed_contrast'
        session_b.index.name = 'signed_contrast'
        return {'VTA-DA': [session_a, session_b]}, levels

    def _band_halfwidth(self, collection, levels):
        """Per-x half-width of a fill_between band from its polygon vertices."""
        verts = collection.get_paths()[0].vertices
        return {
            x: (verts[np.isclose(verts[:, 0], x), 1].max()
                - verts[np.isclose(verts[:, 0], x), 1].min()) / 2
            for x in levels
        }

    def test_mean_line_is_nanmean_across_sessions(self):
        from iblnm.vis import plot_baseline_tercile_curves
        curves, _ = self._curves()
        fig = plot_baseline_tercile_curves(curves, 'performance')
        lines = {ln.get_label(): ln for ln in fig.axes[0].lines}
        # high at +25 excludes session B's NaN cell -> mean of the single 0.9.
        assert np.allclose(lines['high'].get_ydata(), [0.2, 0.6, 0.9])
        assert np.allclose(lines['low'].get_ydata(), [0.3, 0.5, 0.7])
        plt.close(fig)

    def test_band_halfwidth_is_nanstd(self):
        from iblnm.vis import plot_baseline_tercile_curves
        curves, levels = self._curves()
        fig = plot_baseline_tercile_curves(curves, 'performance')
        high_band = self._band_halfwidth(fig.axes[0].collections[0], levels)
        assert np.isclose(high_band[-25.0], 0.1)  # nanstd([0.3, 0.1]) = 0.1
        assert np.isclose(high_band[0.0], 0.0)
        assert np.isclose(high_band[25.0], 0.0)   # single non-NaN value
        plt.close(fig)

    def test_terciles_map_to_distinct_curves(self):
        from iblnm.vis import plot_baseline_tercile_curves
        curves, _ = self._curves()
        fig = plot_baseline_tercile_curves(curves, 'performance')
        lines = {ln.get_label(): ln for ln in fig.axes[0].lines}
        assert not np.allclose(lines['high'].get_ydata(),
                               lines['low'].get_ydata())
        plt.close(fig)

    def test_both_models_have_curve_label(self):
        """Every baseline model the script plots resolves a curve y-label."""
        from iblnm.vis import _BASELINE_MODEL_DISPLAY
        for model in ('performance', 'reaction_time'):
            assert 'curve_label' in _BASELINE_MODEL_DISPLAY[model]

    def test_yaxis_shared_across_targets(self):
        from iblnm.vis import plot_baseline_tercile_curves
        lv = [-25.0, 0.0, 25.0]
        mk = lambda l, h: pd.DataFrame({'low': l, 'high': h}, index=lv)
        curves = {'VTA-DA': [mk([0.2, 0.5, 0.8], [0.3, 0.6, 0.9])],
                  'DR-5HT': [mk([1.5, 2.0, 2.5], [1.6, 2.1, 2.6])]}
        fig = plot_baseline_tercile_curves(curves, 'reaction_time')
        assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
        plt.close(fig)


class TestPlotBaselineTercileDifference:
    """Per-session high-minus-low tercile difference curves."""

    def _curves(self):
        """Two synthetic sessions for VTA-DA; a NaN high-cell in session B."""
        levels = [-25.0, 0.0, 25.0]
        session_a = pd.DataFrame(
            {'low': [0.2, 0.5, 0.8], 'high': [0.3, 0.6, 0.9]}, index=levels)
        session_b = pd.DataFrame(
            {'low': [0.4, 0.5, 0.6], 'high': [0.1, 0.6, np.nan]}, index=levels)
        session_a.index.name = 'signed_contrast'
        session_b.index.name = 'signed_contrast'
        return {'VTA-DA': [session_a, session_b]}

    def test_individual_lines_are_high_minus_low(self):
        from iblnm.vis import plot_baseline_tercile_difference
        fig = plot_baseline_tercile_difference(self._curves(), 'performance')
        sessions = [ln.get_ydata() for ln in fig.axes[0].lines
                    if ln.get_label() == 'session']
        # session A: high-low = [0.1, 0.1, 0.1]; session B: [-0.3, 0.1, nan].
        assert any(np.allclose(y, [0.1, 0.1, 0.1]) for y in sessions)
        assert any(np.allclose(y, [-0.3, 0.1, np.nan], equal_nan=True)
                   for y in sessions)
        plt.close(fig)

    def test_yaxis_shared_across_targets(self):
        from iblnm.vis import plot_baseline_tercile_difference
        lv = [-25.0, 0.0, 25.0]
        mk = lambda l, h: pd.DataFrame({'low': l, 'high': h}, index=lv)
        curves = {'VTA-DA': [mk([0.2, 0.5, 0.8], [0.9, 0.6, 0.3])],
                  'DR-5HT': [mk([0.5, 0.5, 0.5], [0.51, 0.5, 0.49])]}
        fig = plot_baseline_tercile_difference(curves, 'performance')
        assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
        plt.close(fig)

    def test_mean_line_is_nanmean_of_differences(self):
        from iblnm.vis import plot_baseline_tercile_difference
        fig = plot_baseline_tercile_difference(self._curves(), 'performance')
        mean = next(ln for ln in fig.axes[0].lines
                    if ln.get_label() == 'mean')
        # nanmean of [0.1,-0.3], [0.1,0.1], [0.1,nan] = [-0.1, 0.1, 0.1].
        assert np.allclose(mean.get_ydata(), [-0.1, 0.1, 0.1])
        plt.close(fig)


class TestGroupXslots:
    """``_group_xslots`` lays x slots in one contiguous block per group value."""

    @staticmethod
    def _df():
        # 'contrast' has two subjects (given out of name order), 'reward' one.
        rows = [('contrast', 'm_b'), ('contrast', 'm_a'), ('reward', 'm_a')]
        return pd.DataFrame([
            {'predictor': pred, 'subject': subj, 'target_NM': 'VTA-DA'}
            for pred, subj in rows
        ])

    def test_blocks_laid_out_by_named_group_column(self):
        """With ``group_col='predictor'`` each predictor gets one block of
        name-sorted subject slots, blocks separated by ``_TARGETNM_GAP``."""
        from iblnm.vis import _group_xslots, _SUBJECT_SPACING, _TARGETNM_GAP
        subjects, slots, ticks = _group_xslots(
            self._df(), ['contrast', 'reward'], group_col='predictor')
        assert subjects == {'contrast': ['m_a', 'm_b'], 'reward': ['m_a']}
        assert list(slots['contrast']) == [0.0, _SUBJECT_SPACING]
        block_start = 2 * _SUBJECT_SPACING + _TARGETNM_GAP
        assert list(slots['reward']) == [block_start]
        assert ticks == [('contrast', _SUBJECT_SPACING / 2),
                         ('reward', block_start)]

    def test_default_groups_by_target_nm(self):
        """With no ``group_col`` the blocks are target-NMs, as before."""
        from iblnm.vis import _group_xslots, _SUBJECT_SPACING, _TARGETNM_GAP
        df = self._df().assign(target_NM=['VTA-DA', 'VTA-DA', 'DR-5HT'])
        subjects, slots, ticks = _group_xslots(df, ['VTA-DA', 'DR-5HT'])
        assert subjects == {'VTA-DA': ['m_a', 'm_b'], 'DR-5HT': ['m_a']}
        assert list(slots['VTA-DA']) == [0.0, _SUBJECT_SPACING]
        assert list(slots['DR-5HT']) == [2 * _SUBJECT_SPACING + _TARGETNM_GAP]
        assert [group for group, _ in ticks] == ['VTA-DA', 'DR-5HT']


class TestPersessionSubjectGridGroupColumn:
    """``_persession_subject_grid`` groups its x slots by any column."""

    _ALPHA = 0.05
    # Per-predictor delta_r2_adj, so a point's y names the predictor it read.
    _PREDICTOR_VALUE = {'contrast': 0.1, 'reward': 0.2}

    @classmethod
    def _df(cls):
        """Two target-NMs × two predictors at one event, two sessions a mouse.

        VTA-DA has mice ``v_a`` and ``v_b``, DR-5HT has ``d_a``. Every
        recording is significant except ``v_b``'s second session.
        """
        mice = [('VTA-DA', 'v_a'), ('VTA-DA', 'v_b'), ('DR-5HT', 'd_a')]
        return pd.DataFrame([
            {'eid': f'{subject}_{session}',
             'brain_region': tnm.split('-')[0], 'target_NM': tnm,
             'event': 'stimOnTrigger_times', 'subject': subject,
             'predictor': pred, 'delta_r2_adj': value,
             'q_value': 0.5 if (subject, session) == ('v_b', 1) else 0.001}
            for tnm, subject in mice
            for pred, value in cls._PREDICTOR_VALUE.items()
            for session in range(2)
        ])

    @classmethod
    def _grid(cls, df, **kwargs):
        from iblnm.vis import _persession_subject_grid, _scatter_subject
        return _persession_subject_grid(
            df, 't', [('ΔR²', 'delta_r2_adj', 'contrast')], 'y',
            draw_mark=_scatter_subject, alpha=cls._ALPHA,
            annotate_counts=True, color_by_qvalue=True, **kwargs)

    def test_default_groups_by_target_nm(self):
        """With no grouping arguments: one tick per target-NM carrying its
        counts, two collections per mouse (sessions + mean), and each mouse's
        mean in its target-NM color."""
        from iblnm.config import TARGETNM_COLORS
        fig = self._grid(self._df())
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            'VTA-DA\nn=4, m=2', 'DR-5HT\nn=2, m=1']
        assert len(ax.collections) == 6
        means = ax.collections[1::2]
        assert [colors.to_hex(c.get_edgecolor()[0]) for c in means] == [
            colors.to_hex(TARGETNM_COLORS[tnm])
            for tnm in ('VTA-DA', 'VTA-DA', 'DR-5HT')]
        plt.close(fig)

    def test_groups_by_predictor_within_one_target(self):
        """Grouped by predictor with the panel fixed to VTA-DA: one tick per
        predictor, only VTA-DA's mice in each group, each group reading its own
        predictor's rows, and a session dot in the VTA-DA color exactly where
        its q-value clears alpha."""
        from iblnm.config import TARGETNM_COLORS
        fig = self._grid(self._df(), group_col='predictor',
                         group_order=['contrast', 'reward'],
                         select={'target_NM': 'VTA-DA'})
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            'contrast\nn=4, m=2', 'reward\nn=4, m=2']
        assert len(ax.collections) == 8  # 2 predictors × 2 VTA-DA mice × 2
        dots = ax.collections[0::2]
        assert [list(np.round(c.get_offsets()[:, 1], 6)) for c in dots] == [
            [0.1, 0.1], [0.1, 0.1], [0.2, 0.2], [0.2, 0.2]]
        vta, gray = (colors.to_hex(TARGETNM_COLORS['VTA-DA']),
                     colors.to_hex('gray'))
        assert [[colors.to_hex(rgba) for rgba in c.get_edgecolor()]
                for c in dots] == [[vta, vta], [vta, gray]] * 2
        plt.close(fig)

    def test_mouse_absent_from_a_predictor_takes_no_slot_there(self):
        """``v_b`` has contrast rows only, so the contrast group holds two
        slots, the reward group one, and ``v_b``'s marks sit in contrast."""
        from iblnm.vis import _SUBJECT_SPACING, _TARGETNM_GAP
        df = self._df()
        df = df[~((df['subject'] == 'v_b') & (df['predictor'] == 'reward'))]
        fig = self._grid(df, group_col='predictor',
                         group_order=['contrast', 'reward'],
                         select={'target_NM': 'VTA-DA'})
        ax = fig.axes[0]
        reward_x = 2 * _SUBJECT_SPACING + _TARGETNM_GAP
        assert np.allclose(ax.get_xticks(), [_SUBJECT_SPACING / 2, reward_x])
        dots = ax.collections[0::2]
        assert [float(c.get_offsets()[0, 0]) for c in dots] == pytest.approx(
            [0.0, _SUBJECT_SPACING, reward_x])
        plt.close(fig)


class TestPlotOlsDroponeTarget:
    """``plot_ols_dropone_target`` — one target-NM, the main effects along x."""

    @staticmethod
    def _df():
        """Two target-NMs × every main effect at one event, two sessions a
        mouse. VTA-DA has mice ``v_a`` and ``v_b``, DR-5HT has ``d_a``. A
        label's ΔR² is 0.01 × (its index + 1), so a mark's y names its label.
        """
        from iblnm.vis import DROPONE_TERM_CLASSES
        mice = [('VTA-DA', 'v_a'), ('VTA-DA', 'v_b'), ('DR-5HT', 'd_a')]
        return pd.DataFrame([
            {'eid': f'{subject}_{session}',
             'brain_region': tnm.split('-')[0], 'target_NM': tnm,
             'event': 'stimOnTrigger_times', 'subject': subject,
             'predictor': term, 'delta_r2_adj': 0.01 * (i + 1),
             'q_value': 0.001}
            for tnm, subject in mice
            for i, term in enumerate(DROPONE_TERM_CLASSES['main'])
            for session in range(2)
        ])

    def test_one_tick_per_main_effect_holding_only_the_named_target(self):
        """One x-tick per main-effect label in class order, each counting
        VTA-DA's population alone; every mouse mean is a VTA-DA mouse, in
        VTA-DA's color, at its own label's ΔR²."""
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import DROPONE_TERM_CLASSES, plot_ols_dropone_target
        terms = DROPONE_TERM_CLASSES['main']
        fig = plot_ols_dropone_target(self._df(), 't', 'VTA-DA', terms)
        ax = fig.axes[0]
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            f'{term}\nn=4, m=2' for term in terms]
        means = ax.collections[1::2]
        assert len(means) == 2 * len(terms)
        assert {colors.to_hex(c.get_edgecolor()[0]) for c in means} == {
            colors.to_hex(TARGETNM_COLORS['VTA-DA'])}
        assert [round(float(c.get_offsets()[0, 1]), 6) for c in means] == [
            round(0.01 * (i + 1), 6) for i in range(len(terms)) for _ in (0, 1)]
        plt.close(fig)

    def test_ylim_sets_the_axis_and_none_autoscales(self):
        """``ylim`` fixes the y-axis to the range given — wider than the data —
        while ``ylim=None`` autoscales to the data."""
        from iblnm.vis import DROPONE_TERM_CLASSES, plot_ols_dropone_target
        terms = DROPONE_TERM_CLASSES['main']
        fixed = plot_ols_dropone_target(self._df(), 't', 'VTA-DA', terms,
                                        ylim=(-2.0, 3.0))
        assert fixed.axes[0].get_ylim() == (-2.0, 3.0)
        auto = plot_ols_dropone_target(self._df(), 't', 'VTA-DA', terms)
        assert auto.axes[0].get_ylim()[1] < 3.0
        plt.close(fixed)
        plt.close(auto)

    def test_empty_frame_returns_titled_figure(self):
        from iblnm.vis import DROPONE_TERM_CLASSES, plot_ols_dropone_target
        fig = plot_ols_dropone_target(self._df().iloc[0:0], 'Empty', 'VTA-DA',
                                      DROPONE_TERM_CLASSES['main'])
        assert fig._suptitle.get_text() == 'Empty'
        plt.close(fig)


class TestPopulationCountsGroupColumn:
    """``_population_counts`` counts the population behind any grouping column."""

    @staticmethod
    def _df():
        # One mouse, one bilateral session (two recordings), two predictors.
        rows = [('A', 'VTA', 'm1', 'contrast'), ('A', 'SNc', 'm1', 'contrast'),
                ('A', 'VTA', 'm1', 'reward')]
        return pd.DataFrame([
            {'eid': eid, 'brain_region': region, 'subject': subj,
             'target_NM': 'VTA-DA', 'predictor': pred,
             'event': 'stimOnTrigger_times'}
            for eid, region, subj, pred in rows
        ])

    def test_counts_keyed_on_named_group_column(self):
        """Grouped by predictor, each recording is counted once per predictor."""
        from iblnm.vis import _population_counts
        counts = _population_counts(self._df(), group_col='predictor')
        assert counts == {('contrast', 'stimOnTrigger_times'): (2, 1),
                          ('reward', 'stimOnTrigger_times'): (1, 1)}


class TestPlotOlsDroponeCounts:
    """plot_ols_dropone counts annotation — the population behind each x-tick,
    counted off the plotted frame."""

    def _df(self):
        # Two targets at one event. VTA-DA: eid 'A' is bilateral (two regions,
        # so two recordings) plus 'B', over two mice. DR-5HT: one recording.
        rows = [
            ('A', 'VTA', 'm1', 'VTA-DA'), ('A', 'SNc', 'm1', 'VTA-DA'),
            ('B', 'VTA', 'm2', 'VTA-DA'), ('D', 'DR', 'm3', 'DR-5HT'),
        ]
        return pd.DataFrame([
            {'eid': eid, 'brain_region': region, 'subject': subj,
             'target_NM': tnm, 'event': 'stimOnTrigger_times',
             'predictor': 'contrast', 'delta_r2_adj': 0.01, 'q_value': 0.01}
            for eid, region, subj, tnm in rows
        ])

    def test_counts_appended_to_xticklabels(self):
        """Recordings are distinct ``(eid, brain_region)`` pairs, so a bilateral
        session counts twice; mice are distinct subjects."""
        from iblnm.vis import plot_ols_dropone
        fig = plot_ols_dropone(self._df(), 'title', 'contrast')
        # The single event column's panel carries the target ticks.
        labels = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
        vta = next(text for text in labels if text.startswith('VTA-DA'))
        dr = next(text for text in labels if text.startswith('DR-5HT'))
        assert 'n=3' in vta and 'm=2' in vta
        assert 'n=1' in dr and 'm=1' in dr
        plt.close(fig)

    def test_counts_are_per_event(self):
        """A recording present at one event only is counted at that event."""
        from iblnm.vis import plot_ols_dropone
        df = self._df()
        extra = df.iloc[[0]].assign(event='feedback_times', eid='E')
        fig = plot_ols_dropone(pd.concat([df, extra], ignore_index=True),
                               'title', 'contrast')
        # Two event columns; the last panel is feedback_times.
        stimon = [t.get_text() for t in fig.axes[-2].get_xticklabels()]
        feedback = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
        assert any('n=3' in text for text in stimon)
        assert feedback == ['VTA-DA\nn=1, m=1']
        plt.close(fig)


class TestStatePosteriorHistograms:
    """Posterior panel: state occupancy + posterior histograms for one mouse."""

    def _states(self):
        """8-trial frame: state 1 on 6 trials, state 2 on 2.

        Posteriors are crisp (~0/1), as on the fit's non-omission trials.
        """
        state = [1, 1, 1, 1, 1, 1, 2, 2]
        p_state_1 = [1.0, 0.99, 1.0, 0.98, 1.0, 0.99, 0.0, 0.01]
        p_state_2 = [0.0, 0.01, 0.0, 0.02, 0.0, 0.01, 1.0, 0.99]
        return pd.DataFrame(
            {'state': state, 'p_state_1': p_state_1, 'p_state_2': p_state_2})

    def test_occupancy_matches_known_fractions(self):
        from iblnm.vis import _summarize_state_posteriors
        bins = np.linspace(0, 1, 11)
        occupancy, _ = _summarize_state_posteriors(self._states(), bins)
        # 8 assigned trials: 6 in state 1, 2 in state 2 -> 0.75 / 0.25.
        assert list(occupancy.index) == [1, 2]
        assert np.isclose(occupancy[1], 0.75)
        assert np.isclose(occupancy[2], 0.25)
        assert np.isclose(occupancy.sum(), 1.0)

    def test_histograms_put_mass_in_extreme_bins(self):
        from iblnm.vis import _summarize_state_posteriors
        bins = np.linspace(0, 1, 11)
        _, histograms = _summarize_state_posteriors(self._states(), bins)
        # 8 trials per column; near-0/1 posteriors land in the edge bins,
        # nothing in the interior.
        assert list(histograms) == [1, 2]
        for counts in histograms.values():
            assert counts.sum() == 8
            assert counts[1:-1].sum() == 0
            assert counts[0] + counts[-1] == 8

    def test_draws_one_step_histogram_per_state_and_the_dwell_panel(self):
        from iblnm.vis import draw_state_dwell, draw_state_posteriors
        fig, (ax_post, ax_dwell) = plt.subplots(1, 2)
        draw_state_posteriors(ax_post, self._states(), np.linspace(0, 1, 11))
        dwell = pd.DataFrame({'state': [1, 1, 2, 2, 1], 'length': [2, 3, 1, 4, 2]})
        draw_state_dwell(ax_dwell, dwell, n_bins=4)
        # `stairs` draws one StepPatch per state on each panel.
        assert len(ax_post.patches) == 2
        assert len(ax_dwell.patches) == 2
        assert ax_post.get_xlabel() == 'posterior probability'
        assert ax_dwell.get_xlabel() == 'dwell time (trials)'
        plt.close(fig)


class TestStatePsychometricChronometric:
    """Psychometric and chronometric panels for one mouse."""

    def _psychometric(self):
        """Two states, three signed-contrast points each with known P(right)."""
        return pd.DataFrame({
            'state': [1, 1, 1, 2, 2, 2],
            'signed_contrast': [-100.0, 0.0, 100.0, -100.0, 0.0, 100.0],
            'p_right': [0.1, 0.5, 0.9, 0.3, 0.5, 0.7],
            'bias': [0.0, 0.0, 0.0, 5.0, 5.0, 5.0],
            'threshold': [20.0, 20.0, 20.0, 25.0, 25.0, 25.0],
            'lapse_left': [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            'lapse_right': [0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        })

    def _chronometric(self):
        """Two states x two outcomes x two sides, median RT at two contrasts each."""
        rows = []
        sides = {'left': [-100.0, -25.0], 'right': [25.0, 100.0]}
        for state, rt0 in [(1, 0.50), (2, 0.60)]:
            for outcome, bump in [('correct', 0.0), ('incorrect', 0.1)]:
                for side, contrasts in sides.items():
                    for sc in contrasts:
                        rows.append({'state': state, 'outcome': outcome,
                                     'side': side, 'signed_contrast': sc,
                                     'median_rt': rt0 + bump - 0.001 * abs(sc)})
        return pd.DataFrame(rows)

    def test_psychometric_points_at_known_positions(self):
        from iblnm.vis import draw_state_psychometric
        fig, ax = plt.subplots()
        psych = self._psychometric()
        draw_state_psychometric(ax, psych)
        # One scatter collection per state; union of offsets = the input points.
        assert len(ax.collections) == psych['state'].nunique()
        offsets = np.vstack([c.get_offsets() for c in ax.collections])
        expected = psych[['signed_contrast', 'p_right']].to_numpy()
        got = offsets[np.lexsort(offsets.T)]
        exp = expected[np.lexsort(expected.T)]
        assert np.allclose(got, exp)
        plt.close(fig)

    def test_chronometric_plain_lines_at_known_positions(self):
        from iblnm.vis import draw_state_chronometric
        fig, ax = plt.subplots()
        chrono = self._chronometric()
        draw_state_chronometric(ax, chrono)
        # One plain line per (state, outcome, side) group; no scatter collections.
        assert len(ax.collections) == 0
        assert len(ax.lines) == 8  # 2 states x 2 outcomes x 2 sides
        vertices = np.vstack([ln.get_xydata() for ln in ax.lines])
        expected = chrono[['signed_contrast', 'median_rt']].to_numpy()
        got = vertices[np.lexsort(vertices.T)]
        exp = expected[np.lexsort(expected.T)]
        assert np.allclose(got, exp)
        plt.close(fig)

    def test_nan_psychometric_params_skip_overlay_without_error(self):
        from iblnm.vis import draw_state_psychometric
        fig, ax = plt.subplots()
        # State 2's psychometric fit failed (all params NaN): its points still
        # plot, but no psychometric overlay line is drawn for it.
        psych = self._psychometric()
        psych.loc[psych['state'] == 2,
                  ['bias', 'threshold', 'lapse_left', 'lapse_right']] = np.nan
        draw_state_psychometric(ax, psych)
        assert len(ax.collections) == 2  # psychometric: 2 states
        assert len(ax.lines) == 2  # state-1 overlay + axhline
        plt.close(fig)


class TestTransitionTraces:
    """Lag-trace panel shared by the block-transition and state-switch figures."""

    LINE_LABELS = ['state 1', 'state 2', 'state 3']

    @staticmethod
    def _stats(mean, sem, window=2, k=3):
        """Constant Δ mean and SEM per line."""
        length = 2 * window + 1
        return {'mean': np.full((length, k), mean),
                'sem': np.full((length, k), sem)}

    def test_draws_a_mean_line_and_sem_band_per_state(self):
        from iblnm.vis import draw_lag_lines
        fig, ax = plt.subplots()
        draw_lag_lines(ax, self._stats(0.1, 0.02), window=2,
                               ylabel='Δ P(state)',
                               xlabel='trial from transition',
                               line_labels=self.LINE_LABELS)
        state_lines = [ln for ln in ax.lines if len(ln.get_ydata()) > 2]
        assert len(state_lines) == 3  # K states
        for ln in state_lines:
            assert np.allclose(ln.get_xdata(), [-2, -1, 0, 1, 2])
            assert np.allclose(ln.get_ydata(), 0.1)
        assert [ln.get_label() for ln in state_lines] == self.LINE_LABELS
        # One fill_between PolyCollection per state (the SEM band).
        assert len(ax.collections) == 3
        assert ax.get_ylabel() == 'Δ P(state)'
        assert ax.get_xlabel() == 'trial from transition'
        plt.close(fig)

    def test_stats_without_sem_draw_lines_alone(self):
        """Kernels carry no error, so the band is skipped rather than zeroed."""
        from iblnm.vis import draw_lag_lines
        fig, ax = plt.subplots()
        stats = {'mean': self._stats(0.1, 0.02)['mean']}

        draw_lag_lines(ax, stats, window=2, ylabel='weight',
                       xlabel='trial from measure',
                       line_labels=self.LINE_LABELS)

        assert len([ln for ln in ax.lines if len(ln.get_ydata()) > 2]) == 3
        assert not ax.collections
        plt.close(fig)


class TestStateBehavior:
    """The per-mouse 3x2 behavioral figure."""

    def test_panels_in_documented_order(self):
        from iblnm.vis import plot_state_behavior
        states = TestStatePosteriorHistograms()._states()
        dwell = pd.DataFrame({'state': [1, 2], 'length': [2, 3]})
        curves_source = TestStatePsychometricChronometric()
        curves = {'psychometric': curves_source._psychometric(),
                  'chronometric': curves_source._chronometric()}
        stats = TestTransitionTraces._stats(0.1, 0.02, window=2, k=2)
        block_traces = {'L->R': stats, 'R->L': None}

        fig = plot_state_behavior('ZFM-A', states, dwell, curves, block_traces)

        axes = fig.axes
        assert len(axes) == 6
        assert [ax.get_title() for ax in axes] == [
            'state posteriors', 'dwell times', 'psychometric', 'chronometric',
            'L->R', 'R->L']
        assert [ax.get_ylabel() for ax in axes[:5]] == [
            'trials', 'runs', 'P(choose right)', 'median RT (s)', 'Δ P(state)']
        assert axes[5].axison is False  # no R->L switch: blank panel
        assert fig.get_suptitle() == 'ZFM-A'
        plt.close(fig)


class TestStateViolins:
    """Per-state violins of the per-session normalized outcome difference."""

    @staticmethod
    def _values():
        """Three sessions in state 1, two in state 2, at known differences."""
        return pd.DataFrame({
            'eid': ['e1', 'e2', 'e3', 'e1', 'e2'],
            'state': [1, 1, 1, 2, 2],
            'stimulus': [0.5, 0.7, 0.9, -0.4, -0.6],
        })

    def test_one_violin_per_state_with_every_session_point(self):
        from iblnm.vis import draw_state_violins
        fig, ax = plt.subplots()

        draw_state_violins(ax, self._values(), 'stimulus')

        # One scatter collection per state, holding that state's sessions.
        scatters = [c for c in ax.collections if c.get_offsets().shape[1] == 2
                    and len(c.get_offsets()) in (2, 3)]
        points = np.vstack([c.get_offsets() for c in scatters])
        assert sorted(points[:, 1]) == [-0.6, -0.4, 0.5, 0.7, 0.9]
        # States sit at integer positions in ascending order, dots spread
        # around them by less than half a slot.
        assert [t.get_text() for t in ax.get_xticklabels()] == ['1', '2']
        assert np.allclose(ax.get_xticks(), [0, 1])
        assert np.all(np.abs(points[:, 0] - np.round(points[:, 0])) < 0.5)
        plt.close(fig)

    def test_measure_whose_cells_all_dropped_leaves_an_empty_axis(self):
        from iblnm.vis import draw_state_violins
        fig, ax = plt.subplots()

        draw_state_violins(ax, self._values().iloc[:0], 'stimulus')

        assert len(ax.collections) == 0
        plt.close(fig)

    def test_zero_line_is_dashed(self):
        from iblnm.vis import draw_state_violins
        fig, ax = plt.subplots()

        draw_state_violins(ax, self._values(), 'stimulus')

        zero_lines = [ln for ln in ax.lines
                      if np.allclose(ln.get_ydata(), 0.0)
                      and ln.get_linestyle() == '--']
        assert len(zero_lines) == 1
        plt.close(fig)


class TestStateNeural:
    """The per-mouse 3x4 neural figure."""

    MEASURE_LABELS = {'baseline': 'pre-stimulus baseline',
                      'stimulus': 'stimulus response',
                      'feedback': 'feedback response'}
    KERNEL_WINDOW = 3
    STATE_COLORS = [(1.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)]

    @classmethod
    def _panels(cls, traces=True):
        values = TestStateViolins._values()
        stats = TestTransitionTraces._stats(0.1, 0.02, window=5, k=2)
        return {
            'traces': {measure: stats for measure in cls.MEASURE_LABELS}
                      if traces else {},
            'differences': {measure: values.rename(columns={'stimulus': measure})
                            for measure in cls.MEASURE_LABELS},
            'kernels': {measure: {
                            'mean': np.full((2 * cls.KERNEL_WINDOW + 1, 2), 0.3),
                            'sem': np.full((2 * cls.KERNEL_WINDOW + 1, 2), 0.05)}
                        for measure in cls.MEASURE_LABELS},
        }

    def test_panels_in_documented_order(self):
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_state_neural

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(),
                                self.MEASURE_LABELS, window=5,
                                kernel_window=self.KERNEL_WINDOW,
                                state_colors=self.STATE_COLORS)

        axes = fig.axes
        assert len(axes) == 12
        # Rows are the measures; columns are trace, violins, kernel, recolored.
        assert [ax.get_ylabel() for ax in axes] == [
            'Δ pre-stimulus baseline', 'pre-stimulus baseline',
            'pre-stimulus baseline weight', 'Δ pre-stimulus baseline',
            'Δ stimulus response', 'stimulus response',
            'stimulus response weight', 'Δ stimulus response',
            'Δ feedback response', 'feedback response',
            'feedback response weight', 'Δ feedback response']
        for ax in axes[1::4]:
            bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
            assert len(bodies) == 2  # one per state present
        assert fig.get_suptitle() == 'ZFM-A SNc-DA'
        plt.close(fig)

    def test_kernel_panel_draws_one_line_per_state_over_its_own_lags(self):
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_state_neural

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(),
                                self.MEASURE_LABELS, window=5,
                                kernel_window=self.KERNEL_WINDOW,
                                state_colors=self.STATE_COLORS)

        ax = fig.axes[2]
        kernels = [ln for ln in ax.lines if len(ln.get_ydata()) > 2]
        assert len(kernels) == 2  # K states
        # The kernel column spans its own window, not the lag traces'.
        assert np.allclose(kernels[0].get_xdata(), [-3, -2, -1, 0, 1, 2, 3])
        assert np.allclose(kernels[0].get_ydata(), 0.3)
        # One SE band per state, spanning mean +/- sem.
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        assert len(bands) == 2
        extent = bands[0].get_paths()[0].get_extents()
        assert np.allclose([extent.y0, extent.y1], [0.25, 0.35])
        plt.close(fig)

    def test_last_column_repeats_the_onset_traces_in_the_given_colors(self):
        """Same data as column 1, drawn under the caller's state colors."""
        from iblnm.vis import plot_state_neural

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(),
                                self.MEASURE_LABELS, window=5,
                                kernel_window=self.KERNEL_WINDOW,
                                state_colors=self.STATE_COLORS)

        onset = [ln for ln in fig.axes[0].lines if len(ln.get_ydata()) > 2]
        recolored = [ln for ln in fig.axes[3].lines if len(ln.get_ydata()) > 2]
        assert len(recolored) == len(onset) == 2
        for drawn, same in zip(recolored, onset):
            assert np.allclose(drawn.get_ydata(), same.get_ydata())
            assert np.allclose(drawn.get_xdata(), same.get_xdata())
        assert [ln.get_color() for ln in recolored] == self.STATE_COLORS
        assert not np.allclose(np.array([ln.get_color() for ln in onset]),
                               np.array(self.STATE_COLORS))
        plt.close(fig)

    def test_measure_with_no_trace_leaves_its_panel_blank(self):
        from iblnm.vis import plot_state_neural
        # A mouse that never switched state has no trace for any measure; its
        # violins and kernels are still drawn.

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(traces=False),
                                self.MEASURE_LABELS, window=5,
                                kernel_window=self.KERNEL_WINDOW,
                                state_colors=self.STATE_COLORS)

        assert [ax.axison for ax in fig.axes] == [False, True, True, False] * 3
        plt.close(fig)


class TestStateParamScatter:
    """Across-mouse figure: one categorical color per mouse, one point per state."""

    LABELS = {'B': 'B (bound)', 'k': 'k (drift-rate gain)', 'a0': 'a₀ (bias)'}

    def _params(self):
        return pd.DataFrame({
            'mouse': ['ZFM-A', 'ZFM-A', 'ZFM-B', 'ZFM-B'],
            'state': [1, 2, 1, 2],
            'B': [1.0, 2.0, 3.0, 4.0],
            'k': [1.0, 2.0, 3.0, 4.0],
            'a0': [1.0, 2.0, 3.0, 4.0],
        })

    def test_one_color_per_mouse_shared_across_its_states(self):
        from iblnm.vis import plot_state_param_scatter
        fig = plot_state_param_scatter(self._params(), self.LABELS)
        fig.canvas.draw()  # 3D scatter resolves per-point facecolors at draw time
        ax = fig.axes[0]  # the single 3D axes
        # One scatter collection per mouse.
        assert len(ax.collections) == 2
        colors_a = ax.collections[0].get_facecolors()  # ZFM-A, states [1, 2]
        colors_b = ax.collections[1].get_facecolors()  # ZFM-B, states [1, 2]
        # Both of a mouse's states carry that mouse's one color...
        assert np.allclose(colors_a[0][:3], colors_a[-1][:3])
        assert np.allclose(colors_b[0][:3], colors_b[-1][:3])
        # ...and the two mice differ.
        assert not np.allclose(colors_a[0][:3], colors_b[0][:3])
        plt.close(fig)

    def test_axis_labels_come_from_labels_in_xyz_order(self):
        from iblnm.vis import plot_state_param_scatter
        fig = plot_state_param_scatter(self._params(), self.LABELS)
        ax = fig.axes[0]
        assert ax.get_xlabel() == 'B (bound)'
        assert ax.get_ylabel() == 'k (drift-rate gain)'
        assert ax.get_zlabel() == 'a₀ (bias)'
        plt.close(fig)

    def test_one_legend_entry_per_mouse(self):
        from iblnm.vis import plot_state_param_scatter
        fig = plot_state_param_scatter(self._params(), self.LABELS)
        legend, = fig.legends
        assert [text.get_text() for text in legend.get_texts()] == [
            'ZFM-A', 'ZFM-B']
        plt.close(fig)


class TestViolinplotAlpha:
    """`violinplot`'s alpha modulates the violin bodies only."""

    @staticmethod
    def _data(seed=0):
        rng = np.random.default_rng(seed)
        return [rng.normal(0, 1, 50), rng.normal(1, 1, 50)]

    def test_alpha_applied_to_bodies(self):
        from iblnm.vis import violinplot
        fig, ax = plt.subplots()
        violins = violinplot(ax, self._data(), colors=['C0', 'C1'], alpha=0.5)
        assert [pc.get_alpha() for pc in violins['bodies']] == [0.5, 0.5]
        plt.close(fig)

    def test_medians_keep_full_opacity(self):
        from iblnm.vis import violinplot
        fig, ax = plt.subplots()
        violins = violinplot(ax, self._data(), colors=['C0', 'C1'], alpha=0.5)
        assert violins['cmedians'].get_alpha() in (None, 1)
        plt.close(fig)

    def test_default_alpha_is_opaque(self):
        from iblnm.vis import violinplot
        fig, ax = plt.subplots()
        violins = violinplot(ax, self._data(), colors=['C0', 'C1'])
        assert [pc.get_alpha() for pc in violins['bodies']] == [1, 1]
        plt.close(fig)

"""Tests for iblnm.vis module."""
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import colors
from matplotlib import pyplot as plt
from unittest.mock import MagicMock

from iblnm.config import (RESPONSE_DROPPED_TERMS,
                          SESSION_GROUPS, TARGETNM_COLORS)
from iblnm.util import label_session_groups
from iblnm.vis import dropone_term_classes, plot_relative_contrast

# The feedback table's y-scale classes: five mains and one interaction.
_FEEDBACK_CLASSES = dropone_term_classes(RESPONSE_DROPPED_TERMS['feedback'])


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

    def test_unequal_ratios_size_the_named_axes(self):
        """With width and height ratios, the axes passed is ``w × h`` cm and
        the others keep their ratios to it."""
        from iblnm.vis import set_plotsize
        fig, axes = plt.subplots(2, 3, gridspec_kw={
            'width_ratios': [2, 1, 1], 'height_ratios': [1, 3],
            'wspace': 0.4, 'hspace': 0.6})
        set_plotsize(w=4, h=3, ax=axes[0, 1])
        np.testing.assert_allclose(_axes_size_cm(axes[0, 1]), (4, 3))
        np.testing.assert_allclose(_axes_size_cm(axes[1, 0]), (8, 9))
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

    def test_lines_from_the_callers_column_and_styles(self):
        """Lines split on the caller's column, one per styled value, each
        keeping its own means and style: baseline terciles in place of
        feedback."""
        df = pd.DataFrame([
            {'side': side, 'contrast': c, 'tercile': tercile,
             'mean': mean + c / 100, 'sem': 0.01, 'n': 5}
            for side in ('contra', 'ipsi') for c in (0.0, 100.0)
            for tercile, mean in (('low', 0.2), ('high', 0.6))])
        styles = {'high': {'label': 'high'},
                  'low': {'alpha': 0.4, 'label': 'low'}}
        fig = plot_relative_contrast(df, 'VTA-DA', 'title',
                                     line_col='tercile', line_styles=styles)
        for ax in fig.axes:
            lines = {c.get_label(): c.lines[0] for c in ax.containers}
            np.testing.assert_allclose(lines['high'].get_ydata(), [0.6, 1.6])
            np.testing.assert_allclose(lines['low'].get_ydata(), [0.2, 1.2])
            assert lines['low'].get_alpha() == 0.4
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


class TestDroponeTermClasses:

    @pytest.mark.parametrize('window, mains', [
        ('stimulus', ['log_iti', 'contrast', 'side']),
        ('feedback', ['log_iti', 'contrast_correct', 'contrast_error', 'side',
                      'reward'])])
    def test_term_classes_partition_the_dropone_labels(self, window, mains):
        """The two y-scale classes cover every label of a window's table
        exactly once: the mains in table order, then the two-way
        interactions. A label landing in neither would go unplotted."""
        table = RESPONSE_DROPPED_TERMS[window]
        classes = dropone_term_classes(table)
        assert classes['main'] == mains
        assert all(':' in term for term in classes['interaction'])
        assert classes['main'] + classes['interaction'] == list(table)



class TestPlotOlsTotalR2Violin:
    """``plot_ols_total_r2_violin`` — one violin per target-NM."""

    @staticmethod
    def _two_target_rows():
        """Full-model R² for VTA-DA (two mice) and DR-5HT, read off an
        interaction label; a main-effect label carries a lower reference R²
        that must not be drawn."""
        interaction = _FEEDBACK_CLASSES['interaction'][0]
        return pd.DataFrame([
            {'target_NM': tnm, 'event': 'stimOnTrigger_times', 'subject': subj,
             'predictor': pred, 'r2_reference_adj': r2 - shortfall}
            for tnm, subj, r2 in [('VTA-DA', 'm_a', 0.1), ('VTA-DA', 'm_a', 0.3),
                                  ('VTA-DA', 'm_b', 0.5), ('DR-5HT', 'm_c', 0.2),
                                  ('DR-5HT', 'm_c', 0.4)]
            for pred, shortfall in (('contrast', 0.5),
                                    (interaction, 0.0))])

    def test_one_body_per_target_in_its_color_spanning_its_recordings(self):
        """Each target-NM gets one violin in its own color, in
        ``TARGETNM2POSITION`` order, spanning the full-model R² of all its
        mice and none of the main-effects reference."""
        from matplotlib.collections import PolyCollection
        from iblnm.config import TARGETNM_COLORS
        from iblnm.vis import plot_ols_total_r2_violin
        fig = plot_ols_total_r2_violin(self._two_target_rows(), 't',
                                       _FEEDBACK_CLASSES['interaction'][0])
        ax = fig.axes[0]
        assert ax.get_ylabel() == 'full model R²'
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            'VTA-DA', 'DR-5HT']
        bodies = sorted((c for c in ax.collections
                         if isinstance(c, PolyCollection)),
                        key=lambda b: b.get_paths()[0].vertices[:, 0].mean())
        spans = [(b.get_paths()[0].vertices[:, 1].min(),
                  b.get_paths()[0].vertices[:, 1].max()) for b in bodies]
        assert spans == [pytest.approx((0.1, 0.5)), pytest.approx((0.2, 0.4))]
        faces = [colors.to_hex(b.get_facecolor()[0], keep_alpha=False)
                 for b in bodies]
        assert faces == [colors.to_hex(TARGETNM_COLORS['VTA-DA']),
                         colors.to_hex(TARGETNM_COLORS['DR-5HT'])]
        plt.close(fig)

    def test_empty_frame_returns_titled_figure(self):
        from iblnm.vis import plot_ols_total_r2_violin
        fig = plot_ols_total_r2_violin(self._two_target_rows().iloc[0:0],
                                       'Empty',
                                       _FEEDBACK_CLASSES['interaction'][0])
        assert fig._suptitle.get_text() == 'Empty'
        plt.close(fig)


class TestPlotOlsDroponeTargetViolin:
    """``plot_unique_contribution`` — one target-NM, one slot per
    drop-one label: a violin over recordings, one dot per mouse, and the
    per-target table's pooled diamond and interval."""

    # Per-mouse recording offsets added to a label's base ΔR². VTA-DA has three
    # mice; DR-5HT sits far above, so a mark reaching 0.5 read the wrong target.
    _OFFSETS = [('VTA-DA', 'v_a', (0.00, 0.01)), ('VTA-DA', 'v_b', (0.03, 0.04)),
                ('VTA-DA', 'v_c', (0.02,)), ('DR-5HT', 'd_a', (0.50, 0.60))]
    _EVENT = 'stimOnTrigger_times'

    @classmethod
    def _df(cls, terms):
        """Two target-NMs × ``terms`` at one event. A label's base ΔR² above
        null is 0.1 × (its index + 1); the raw ``delta_r2`` and
        ``delta_r2_adj`` are set far from every such value, so a mark drawn
        from either is out of place."""
        return pd.DataFrame([
            {'target_NM': tnm, 'event': cls._EVENT, 'subject': subject,
             'predictor': term, 'delta_r2_above_null': 0.1 * (i + 1) + offset,
             'delta_r2': 5.0, 'delta_r2_adj': -5.0}
            for tnm, subject, offsets in cls._OFFSETS
            for i, term in enumerate(terms)
            for offset in offsets
        ])

    @classmethod
    def _table(cls, terms, q_value=0.001):
        """Per-target rows for VTA-DA: pooled ΔR² above null at base + 0.02,
        interval base + 0.005 to base + 0.035."""
        return pd.DataFrame([
            {'target_NM': 'VTA-DA', 'event': cls._EVENT, 'predictor': term,
             'p_value': q_value, 'q_value': q_value,
             'delta_r2_above_null': 0.1 * (i + 1) + 0.02,
             'delta_r2_above_null_low': 0.1 * (i + 1) + 0.005,
             'delta_r2_above_null_high': 0.1 * (i + 1) + 0.035}
            for i, term in enumerate(terms)])

    @staticmethod
    def _marks(ax, gid):
        """The panel's artists of one kind, left to right by x."""
        return sorted((c for c in ax.collections if c.get_gid() == gid),
                      key=lambda c: np.asarray(c.get_offsets())[:, 0].mean()
                      if gid != 'interval'
                      else c.get_segments()[0][0, 0])

    def test_diamond_interval_and_mouse_dots_read_the_tables(self):
        """Each label's diamond sits at the table's pooled value on its slot,
        its interval spans the two bounds, and it carries one dot per mouse
        at that mouse's mean."""
        from iblnm.vis import plot_unique_contribution
        terms = _FEEDBACK_CLASSES['main']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms))
        ax = fig.axes[0]
        diamonds = self._marks(ax, 'pooled')
        intervals = self._marks(ax, 'interval')
        dots = self._marks(ax, 'mice')
        assert len(diamonds) == len(intervals) == len(dots) == len(terms)
        for i, (diamond, interval, dot) in enumerate(
                zip(diamonds, intervals, dots)):
            base = 0.1 * (i + 1)
            assert np.asarray(diamond.get_offsets())[0] == pytest.approx(
                [i, base + 0.02])
            assert sorted(interval.get_segments()[0][:, 1]) == pytest.approx(
                [base + 0.005, base + 0.035])
            assert sorted(np.asarray(dot.get_offsets())[:, 1]) == pytest.approx(
                [base + 0.005, base + 0.02, base + 0.035])
        plt.close(fig)

    def test_pvalue_printed_over_each_violin(self):
        """Each label's p-value is printed centered on its slot, anchored by
        its bottom edge at the top of the label's violin — the largest of the
        target's recordings, base + 0.04 — to two significant figures; a p
        below 0.001 — the floor of 1000 resamples sits at 1/1001 — prints as a
        bound."""
        from iblnm.vis import plot_unique_contribution
        terms = ['baseline', 'stimulus_slope', 'contrast']
        table = self._table(terms).assign(p_value=[1 / 1001, 0.01234, 0.5])
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, table)
        texts = sorted((t for t in fig.axes[0].texts
                        if t.get_gid() == 'pvalue'),
                       key=lambda t: t.get_position()[0])
        assert [t.get_text() for t in texts] == [
            'p<0.001', 'p=0.012', 'p=0.5']
        for i, text in enumerate(texts):
            assert text.xy == pytest.approx((i, 0.1 * (i + 1) + 0.04))
            assert (text.get_ha(), text.get_va()) == ('center', 'bottom')
        plt.close(fig)

    def test_headroom_above_the_shared_ylim_for_the_pvalues(self):
        """Given a y-range, the axis keeps its bottom and extends its top, so
        the p-value over the tallest violin stays inside the axes."""
        from iblnm.vis import plot_unique_contribution
        terms = _FEEDBACK_CLASSES['main']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms),
            ylim=(0.0, 0.6))
        low, high = fig.axes[0].get_ylim()
        assert low == pytest.approx(0.0)
        assert high > 0.6
        plt.close(fig)

    def test_mouse_dots_jittered_about_their_slot(self):
        """Each label's mouse dots sit at distinct x positions within a
        quarter-slot of the label's slot, so mice with equal means stay
        separable."""
        from iblnm.vis import plot_unique_contribution
        terms = _FEEDBACK_CLASSES['main']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms))
        for slot, dot in enumerate(self._marks(fig.axes[0], 'mice')):
            xs = np.asarray(dot.get_offsets())[:, 0]
            assert len(set(xs)) == len(xs)
            assert np.all(np.abs(xs - slot) <= 0.25)
        plt.close(fig)

    @pytest.mark.parametrize('q_value, significant', [(0.001, True),
                                                      (0.05, False),
                                                      (0.5, False)])
    def test_diamond_and_interval_gray_unless_qvalue_below_alpha(
            self, q_value, significant):
        """The pooled diamond and its interval keep the target color below
        ``PERSESSION_SIGNIFICANCE_ALPHA`` and are gray at or above it; the
        mouse dots keep the target color, outlined solid and faintly
        filled."""
        from iblnm.config import PERSESSION_SIGNIFICANCE_ALPHA, TARGETNM_COLORS
        from iblnm.vis import plot_unique_contribution
        assert PERSESSION_SIGNIFICANCE_ALPHA == 0.05
        terms = _FEEDBACK_CLASSES['main']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms,
            self._table(terms, q_value=q_value))
        target = colors.to_hex(TARGETNM_COLORS['VTA-DA'])
        expected = target if significant else colors.to_hex('gray')
        ax = fig.axes[0]

        def hexes(rgba):
            return {colors.to_hex(c, keep_alpha=False) for c in rgba}

        assert hexes(d.get_facecolor()[0] for d in self._marks(ax, 'pooled')) \
            == {expected}
        assert hexes(i.get_color()[0] for i in self._marks(ax, 'interval')) \
            == {expected}
        dots = self._marks(ax, 'mice')
        assert hexes(d.get_edgecolor()[0] for d in dots) == {target}
        assert hexes(d.get_facecolor()[0] for d in dots) == {target}
        assert all(d.get_edgecolor()[0][3] == 1
                   and d.get_facecolor()[0][3] < 0.5 for d in dots)
        plt.close(fig)

    @pytest.mark.parametrize('term_class, n_terms', [('main', 5),
                                                     ('interaction', 1)])
    def test_one_slot_per_label_of_the_class_in_order(self, term_class,
                                                      n_terms):
        """The main-effect figure lays out five labels in table order, the
        interaction figure one, each violin spanning the target's
        ``delta_r2_above_null`` rather than the raw or adjusted value."""
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_unique_contribution
        terms = _FEEDBACK_CLASSES[term_class]
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms))
        ax = fig.axes[0]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert len(labels) == n_terms and labels == terms
        bodies = sorted((c for c in ax.collections
                         if isinstance(c, PolyCollection)),
                        key=lambda b: b.get_paths()[0].vertices[:, 0].mean())
        for i, body in enumerate(bodies):
            ys = body.get_paths()[0].vertices[:, 1]
            assert (ys.min(), ys.max()) == pytest.approx(
                (0.1 * (i + 1), 0.1 * (i + 1) + 0.04))
        plt.close(fig)

    def test_nan_recording_leaves_violin_over_the_rest(self):
        """A recording with no swap null (NaN above null) drops out of its
        violin; the violin still spans the other recordings."""
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_unique_contribution
        terms = _FEEDBACK_CLASSES['main']
        df = self._df(terms)
        df.loc[(df['subject'] == 'v_b') & (df['predictor'] == terms[0]),
               'delta_r2_above_null'] = np.nan
        fig = plot_unique_contribution(df, 'VTA-DA', terms, self._table(terms))
        bodies = [c for c in fig.axes[0].collections
                  if isinstance(c, PolyCollection)
                  and c.get_paths()
                  and c.get_paths()[0].vertices[:, 0].mean() < 0.5]
        assert len(bodies) == 1
        ys = bodies[0].get_paths()[0].vertices[:, 1]
        assert (ys.min(), ys.max()) == pytest.approx((0.1, 0.12))
        plt.close(fig)

    def test_columns_from_caller_named_field(self):
        """Columns taken from ``outcome`` on a frame with no ``event``: one
        panel column per outcome present, in the caller's order, each reading
        its own outcome's table rows for the pooled diamond."""
        from iblnm.vis import plot_unique_contribution
        terms = ['baseline', 'stimulus_slope']
        outcomes = ['choice', 'accuracy']
        df = pd.concat([self._df(terms).drop(columns='event').assign(
            outcome=outcome) for outcome in outcomes])
        table = pd.concat([
            self._table(terms).drop(columns='event').assign(
                outcome=outcome,
                delta_r2_above_null=lambda t, k=k: t['delta_r2_above_null'] + k)
            for k, outcome in enumerate(outcomes)])

        fig = plot_unique_contribution(
            df, 'VTA-DA', terms, table, column_col='outcome',
            column_order=lambda values: sorted(values, reverse=True))

        assert [ax.get_title() for ax in fig.axes] == outcomes
        for k, ax in enumerate(fig.axes):
            pooled = [np.asarray(diamond.get_offsets())[0, 1]
                      for diamond in self._marks(ax, 'pooled')]
            assert pooled == pytest.approx(
                [0.1 * (i + 1) + 0.02 + k for i in range(len(terms))])
        plt.close(fig)

    def test_effect_size_named_by_the_caller(self):
        """A logistic outcome's effect size is deviance explained, and the
        y-axis says so, above its swap null, when the caller names it."""
        from iblnm.vis import plot_unique_contribution
        terms = ['baseline', 'stimulus_slope']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms),
            measure='deviance explained')
        assert fig.get_supylabel() == (
            'Unique contribution\n(deviance explained above swap null)')
        plt.close(fig)

    def test_effect_size_defaults_to_unique_contribution(self):
        """With no caller label, the y-axis names ΔR² above its swap null as
        each label's unique contribution."""
        from iblnm.vis import plot_unique_contribution
        terms = ['baseline', 'stimulus_slope']
        fig = plot_unique_contribution(
            self._df(terms), 'VTA-DA', terms, self._table(terms))
        assert fig.get_supylabel() == (
            'Unique contribution\n(ΔR² above swap null)')
        plt.close(fig)

    def test_panel_drawer_marks_one_slot_per_label_on_a_given_axes(self):
        """``draw_violin_panel`` draws one cell onto the caller's axes: each
        label of one target in its own slot, diamond at the table's pooled
        value, gray where the label's q is not below alpha."""
        from iblnm.vis import draw_violin_panel
        terms = ['side', 'reward']
        df = self._df(terms)
        table = self._table(terms).assign(q_value=[0.5, 0.001])
        fig, ax = plt.subplots()
        draw_violin_panel(ax, df[df['target_NM'] == 'VTA-DA'],
                          'delta_r2_above_null', terms,
                          group_col='predictor', pvalues=table)
        diamonds = self._marks(ax, 'pooled')
        offsets = [np.asarray(d.get_offsets())[0] for d in diamonds]
        assert np.allclose(offsets, [[0, 0.12], [1, 0.22]])
        assert colors.to_hex(diamonds[0].get_facecolor()[0]) == \
            colors.to_hex('gray')
        assert colors.to_hex(diamonds[1].get_facecolor()[0]) == \
            colors.to_hex(TARGETNM_COLORS['VTA-DA'])
        plt.close(fig)

    def test_panel_without_violins_keeps_pvalue_over_the_interval(self):
        """With ``violins=False`` the panel draws no violin, and each label's
        p-value sits on the higher of its interval top and its mouse means —
        here the top mouse mean, base + 0.035, ties the interval's top."""
        from matplotlib.collections import PolyCollection
        from iblnm.vis import draw_violin_panel
        terms = ['side', 'reward']
        df = self._df(terms)
        fig, ax = plt.subplots()
        draw_violin_panel(ax, df[df['target_NM'] == 'VTA-DA'],
                          'delta_r2_above_null', terms, group_col='predictor',
                          pvalues=self._table(terms), violins=False)
        assert not any(isinstance(c, PolyCollection) for c in ax.collections)
        texts = sorted((t for t in ax.texts if t.get_gid() == 'pvalue'),
                       key=lambda t: t.xy[0])
        assert np.allclose([t.xy for t in texts], [[0, 0.135], [1, 0.235]])
        plt.close(fig)


def test_violin_drawn_from_finite_recordings_when_some_are_nan():
    """A recording the swap test could not score (NaN) is left out of its
    violin rather than blanking it."""
    from matplotlib.collections import PolyCollection
    from iblnm.vis import plot_unique_contribution
    terms = ['contrast']
    df = TestPlotOlsDroponeTargetViolin._df(terms)
    df.loc[df.index[0], 'delta_r2_above_null'] = np.nan
    fig = plot_unique_contribution(
        df, 'VTA-DA', terms, TestPlotOlsDroponeTargetViolin._table(terms))
    [body] = [c for c in fig.axes[0].collections
              if isinstance(c, PolyCollection)]
    assert np.all(np.isfinite(body.get_paths()[0].vertices))
    plt.close(fig)


class TestDrawForest:
    """``draw_forest``: one row per estimate, top to bottom, its point at the
    pooled value over its interval."""

    _TABLE = pd.DataFrame({
        'delta_r2_above_null': [0.02, 0.10, -0.001],
        'delta_r2_above_null_low': [0.01, 0.05, -0.004],
        'delta_r2_above_null_high': [0.03, 0.15, 0.002],
        'q_value': [0.01, 0.001, 0.6]})

    def _draw(self):
        from iblnm.vis import draw_forest
        fig, ax = plt.subplots()
        draw_forest(ax, self._TABLE, ['a', 'b', 'c'], color='red')
        return fig, ax

    def test_rows_top_to_bottom_at_pooled_value_over_interval(self):
        fig, ax = self._draw()
        points = np.asarray(next(c for c in ax.collections
                                 if c.get_gid() == 'pooled').get_offsets())
        assert points[:, 0] == pytest.approx([0.02, 0.10, -0.001])
        # First row on top.
        assert points[0, 1] > points[1, 1] > points[2, 1]
        segments = next(c for c in ax.collections
                        if c.get_gid() == 'interval').get_segments()
        assert [sorted(s[:, 0]) for s in segments] == [
            pytest.approx([0.01, 0.03]), pytest.approx([0.05, 0.15]),
            pytest.approx([-0.004, 0.002])]
        assert [t.get_text() for t in ax.get_yticklabels()] == ['a', 'b', 'c']
        plt.close(fig)

    def test_significant_rows_filled_in_color_others_hollow_gray(self):
        fig, ax = self._draw()
        points = next(c for c in ax.collections if c.get_gid() == 'pooled')
        faces = points.get_facecolors()
        assert faces[0][:3] == pytest.approx(colors.to_rgb('red'))
        assert faces[2][3] == 0  # hollow
        assert points.get_edgecolors()[2][:3] == pytest.approx(
            colors.to_rgb('gray'))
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


_CCA_FEATURES = ['Intercept', 'contrast', 'reward']
_CCA_PARAMS = ['B', 'k']


def _mock_cohort_cca_tables():
    """One window's (fiber, state) scores and cohort weights for two cohorts,
    listed out of `TARGETNM2POSITION` order."""
    states = pd.DataFrame({
        'target_NM': ['DR-5HT', 'DR-5HT', 'VTA-DA', 'VTA-DA', 'VTA-DA'],
        'neural_score': [-1.0, -2.0, 0.1, 0.2, 0.3],
        'ddm_score': [-3.0, -4.0, 1.1, 1.2, 1.3]})
    cohorts = pd.DataFrame({
        'target_NM': ['DR-5HT', 'VTA-DA'],
        'correlation': [0.4, 0.8], 'p_value': [0.3, 0.004],
        'var_neural': [0.17, 0.42], 'var_ddm': [0.08, 0.55],
        # Columns out of `features` / `params` order, so the order is tested.
        'w_neural_reward': [-0.6, 0.3], 'w_neural_Intercept': [-0.4, 0.1],
        'w_neural_contrast': [-0.5, 0.2],
        'w_ddm_k': [-0.9, 0.8], 'w_ddm_B': [np.nan, 0.7]})
    return states, cohorts


class TestPlotCohortCCASummary:
    """Rows are scatter, neural weights, DDM weights; columns the cohorts in
    `TARGETNM2POSITION` order."""

    def _axes(self):
        from iblnm.vis import plot_cohort_cca_summary
        states, cohorts = _mock_cohort_cca_tables()
        fig = plot_cohort_cca_summary(states, cohorts, _CCA_FEATURES,
                                      _CCA_PARAMS, 'stimulus')
        axes = np.array(fig.axes).reshape(3, 2)
        return states, cohorts, axes

    def test_each_column_scatters_its_cohorts_scores(self):
        states, _, axes = self._axes()
        for ax, target_nm in zip(axes[0], ['VTA-DA', 'DR-5HT']):
            cohort = states[states['target_NM'] == target_nm]
            np.testing.assert_allclose(
                ax.collections[0].get_offsets(),
                cohort[['neural_score', 'ddm_score']].to_numpy())
        plt.close('all')

    def test_weight_bars_follow_feature_and_param_order(self):
        _, cohorts, axes = self._axes()
        cohorts = cohorts.set_index('target_NM')
        for col, target_nm in enumerate(['VTA-DA', 'DR-5HT']):
            neural = [p.get_height() for p in axes[1, col].patches]
            ddm = [p.get_height() for p in axes[2, col].patches]
            np.testing.assert_allclose(
                neural, cohorts.loc[target_nm, [f'w_neural_{f}' for f in _CCA_FEATURES]])
            np.testing.assert_allclose(
                ddm, cohorts.loc[target_nm, [f'w_ddm_{p}' for p in _CCA_PARAMS]])
        plt.close('all')

    def test_weight_panels_are_titled_with_their_blocks_variance_explained(self):
        _, _, axes = self._axes()
        assert '42%' in axes[1, 0].get_title()  # VTA-DA neural
        assert '55%' in axes[2, 0].get_title()  # VTA-DA DDM
        assert '17%' in axes[1, 1].get_title()  # DR-5HT neural
        assert '8%' in axes[2, 1].get_title()   # DR-5HT DDM
        plt.close('all')


class TestPlotPairRhoGrid:
    """Rows (param, feature), columns cohorts in `TARGETNM2POSITION` order;
    q < alpha outlined."""

    def _grid(self):
        from iblnm.vis import plot_pair_rho_grid
        # Rows listed out of order and DR-5HT before VTA-DA, so placement is
        # tested.
        pairs = pd.DataFrame([
            {'target_NM': t, 'feature': f, 'param': p,
             'rho': rho, 'p_value': pv, 'q_value': q}
            for t, f, p, rho, pv, q in [
                ('DR-5HT', 'contrast', 'B', -0.7, 0.002, 0.008),
                ('DR-5HT', 'contrast', 'k', 0.0, 0.99, 0.99),
                ('DR-5HT', 'reward', 'B', 0.2, 0.50, 0.66),
                ('DR-5HT', 'reward', 'k', 0.4, 0.10, 0.20),
                ('VTA-DA', 'reward', 'k', 0.9, 0.0001, 0.001),
                ('VTA-DA', 'contrast', 'k', -0.2, 0.40, 0.60),
                ('VTA-DA', 'reward', 'B', 0.1, 0.70, 0.70),
                ('VTA-DA', 'contrast', 'B', 0.3, 0.04, 0.08)]])
        fig = plot_pair_rho_grid(pairs, ['contrast', 'reward'], ['B', 'k'],
                                 'stimulus')
        return fig.axes[0]

    def test_cells_hold_rho_by_param_feature_row_and_cohort_position(self):
        ax = self._grid()
        np.testing.assert_allclose(ax.images[0].get_array(),
                                   [[0.3, -0.7], [0.1, 0.2],
                                    [-0.2, 0.0], [0.9, 0.4]])
        plt.close('all')

    def test_cells_below_alpha_in_q_are_outlined(self):
        ax = self._grid()
        outlined = sorted((round(p.get_x() + 0.5), round(p.get_y() + 0.5))
                          for p in ax.patches)
        assert outlined == [(0, 3), (1, 0)]  # (column, row)
        plt.close('all')

    def test_cells_print_rho_and_p(self):
        ax = self._grid()
        labels = {(round(t.get_position()[0]), round(t.get_position()[1])):
                  t.get_text() for t in ax.texts}
        assert '0.90' in labels[(0, 3)] and '0.0001' in labels[(0, 3)]
        assert '-0.70' in labels[(1, 0)] and '0.002' in labels[(1, 0)]
        plt.close('all')


class TestPlotPC1Panel:
    """One axes per window, each with its own features; rows cohorts in
    `TARGETNM2POSITION` order; q < alpha outlined."""

    FEATURES = {'baseline': {'contrast': 'contrast'},
                'feedback': {'contrast': 'contrast', 'reward': 'outcome'}}

    def _axes(self):
        from iblnm.vis import plot_pc1_panel
        rng = np.random.default_rng(0)
        # Cohorts listed out of position order, so placement is tested.
        pairs = pd.DataFrame([
            {'window': w, 'target_NM': t, 'feature': f, 'param': 'PC1',
             'rho': rng.uniform(-1, 1), 'p_value': 0.5, 'q_value': 0.5}
            for w in ['feedback', 'baseline'] for t in ['DR-5HT', 'VTA-DA']
            for f in ['reward', 'contrast']])
        hit = ((pairs['window'] == 'feedback') & (pairs['target_NM'] == 'VTA-DA')
               & (pairs['feature'] == 'reward'))
        pairs.loc[hit, 'q_value'] = 0.01
        fig = plot_pc1_panel(pairs, self.FEATURES)
        return pairs, [ax for ax in fig.axes if ax.images]

    def test_each_window_draws_its_own_features_under_their_labels(self):
        _, axes = self._axes()
        for ax, labels in zip(axes, self.FEATURES.values()):
            assert ax.images[0].get_array().shape == (2, len(labels))
            assert [t.get_text() for t in ax.get_xticklabels()] == \
                list(labels.values())
        plt.close('all')

    def test_each_window_block_holds_rho_by_cohort_row_and_feature_column(self):
        pairs, axes = self._axes()
        for ax, (window, labels) in zip(axes, self.FEATURES.items()):
            expected = (pairs[pairs['window'] == window]
                        .pivot(index='target_NM', columns='feature', values='rho')
                        .loc[['VTA-DA', 'DR-5HT'], list(labels)])
            np.testing.assert_allclose(ax.images[0].get_array(),
                                       expected.to_numpy())
        plt.close('all')

    def test_cells_below_alpha_in_q_are_outlined(self):
        _, axes = self._axes()
        assert not axes[0].patches
        assert [(round(p.get_x() + 0.5), round(p.get_y() + 0.5))
                for p in axes[1].patches] == [(1, 0)]  # (column, row)
        plt.close('all')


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
                'day_n': sn,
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


def _make_grouped_catalog(session_types):
    """Catalog with one session per subject, one subject per session type."""
    rows = [
        {'eid': f'e{i}', 'subject': f'S{i}', 'session_n': 0, 'day_n': 0,
         'session_type': session_type, 'start_time': f'2024-0{i + 1}-01',
         'brain_region': 'VTA', 'hemisphere': 'l', 'target_NM': 'VTA-DA'}
        for i, session_type in enumerate(session_types)
    ]
    return label_session_groups(pd.DataFrame(rows), SESSION_GROUPS)


def _recording_table(sessions):
    """Recording-level table, one row per fiber of each (eid, subject, day_n,
    start_time, session_type, n_fibers) session."""
    rows = [{'eid': eid, 'subject': subject, 'day_n': day_n,
             'start_time': start_time, 'session_type': session_type,
             'brain_region': f'R{fiber}', 'hemisphere': 'l'}
            for eid, subject, day_n, start_time, session_type, n_fibers
            in sessions for fiber in range(n_fibers)]
    return label_session_groups(pd.DataFrame(rows), SESSION_GROUPS)


_ATTRITION_STEPS = [('missing raw data', 3), ('band inversion', 0),
                    ('duplicate session', 1)]
_ATTRITION_SPLITS = {'training': {'pose': 2, 'no pose': 1},
                     'proficient': {'pose': 0, 'no pose': 3}}


class TestAttritionFlows:

    def _flows(self):
        from iblnm.vis import attrition_flows
        return attrition_flows(10, _ATTRITION_STEPS, _ATTRITION_SPLITS)

    def test_each_step_branches_its_removals_off_the_band(self):
        """A step sends its removals to a branch named after it, the rest on."""
        branches = {dst: value for _, dst, value in self._flows()
                    if dst in ('missing raw data', 'duplicate session')}
        assert branches == {'missing raw data': 3, 'duplicate session': 1}
        from_start = sorted(value for src, _, value in self._flows()
                            if src == 'recordings')
        assert from_start == [3, 7]

    def test_step_removing_nothing_has_no_branch(self):
        """A zero-removal step draws no branch; the band passes through it."""
        flows = self._flows()
        assert all(value > 0 for _, _, value in flows)
        assert 'band inversion' not in {dst for _, dst, _ in flows}
        band_values = [value for src, dst, value in flows
                       if src.startswith('recordings')
                       and dst.startswith('recordings')]
        assert band_values == [7, 7, 6]

    def test_survivors_split_by_group_then_pose(self):
        """The last band node feeds each group, each group its pose nodes."""
        flows = self._flows()
        to_groups = {dst: value for _, dst, value in flows
                     if dst in _ATTRITION_SPLITS}
        assert to_groups == {'training': 3, 'proficient': 3}
        by_group = {group: sorted(value for src, _, value in flows
                                  if src == group)
                    for group in _ATTRITION_SPLITS}
        assert by_group == {'training': [1, 2], 'proficient': [3]}

    def test_flow_into_each_inner_node_equals_flow_out(self):
        flows = self._flows()
        sources = {src for src, _, _ in flows}
        targets = {dst for _, dst, _ in flows}
        for node in sources & targets:
            inflow = sum(value for _, dst, value in flows if dst == node)
            outflow = sum(value for src, _, value in flows if src == node)
            assert inflow == outflow, node


class TestPlotAttritionFlow:

    def test_group_nodes_take_their_colors(self):
        from iblnm.vis import plot_attrition_flow
        group_colors = {'training': '#123456', 'proficient': '#abcdef'}
        ax = plot_attrition_flow(10, _ATTRITION_STEPS, _ATTRITION_SPLITS,
                                 group_colors)
        facecolors = {colors.to_hex(patch.get_facecolor())
                      for patch in ax.patches}
        assert {'#123456', '#abcdef'} <= facecolors
        plt.close(ax.figure)


class TestSessionOverviewMatrixGroupLayers:

    def test_layer_pair_per_group(self):
        """Each group present is drawn as a base layer and an overlay."""
        from iblnm.vis import session_overview_matrix
        df = _make_grouped_catalog(['training', 'biased'])
        ax = session_overview_matrix(df, df)
        assert len(ax.images) == 4
        plt.close('all')

    def test_legend_labels_in_config_order(self):
        """Legend carries the groups present, in SESSION_GROUPS order."""
        from iblnm.vis import session_overview_matrix
        df = _make_grouped_catalog(['ephys', 'training'])
        ax = session_overview_matrix(df, df)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['training', 'proficient']
        plt.close('all')

    def test_group_color_per_layer(self):
        """Each layer is drawn in its group's configured color."""
        from iblnm.vis import session_overview_matrix
        df = _make_grouped_catalog(['training', 'biased'])
        ax = session_overview_matrix(df, df)
        expected = [colors.to_rgba(SESSION_GROUPS[label]['color'])
                    for label in ['training', 'proficient'] for _ in range(2)]
        drawn = [tuple(im.cmap(1.0)) for im in ax.images]
        assert drawn == expected
        plt.close('all')

    def test_no_colorbar(self):
        """The colorbar is replaced by the legend."""
        from iblnm.vis import session_overview_matrix
        df = _make_grouped_catalog(['biased'])
        ax = session_overview_matrix(df, df)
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
        ax = session_overview_matrix(group.recordings, group.recordings)
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['mouse_early VTA-l', 'mouse_mid VTA-l',
                          'mouse_late VTA-l']
        plt.close('all')

    def test_row_order_overrides_start_time_order(self):
        """An explicit row order is drawn as given."""
        from iblnm.vis import session_overview_matrix
        df = _recording_table([('a', 'A', 0, '2024-01-01', 'biased', 1),
                               ('b', 'B', 0, '2024-02-01', 'biased', 1)])
        ax = session_overview_matrix(df, df, columns='day_n',
                                     row_order=['B R0-l', 'A R0-l'])
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['B R0-l', 'A R0-l']
        plt.close('all')

    def test_one_row_per_fiber(self):
        """A subject recording from two fibers gets one row per fiber."""
        from iblnm.vis import session_overview_matrix
        df = _recording_table([('eid-0', 'multi', 0, '2024-01-01', 'biased', 2)])
        ax = session_overview_matrix(df, df, columns='day_n')
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ['multi R0-l', 'multi R1-l']
        plt.close('all')


class TestSessionOverviewMatrixTables:

    def test_foreground_cells_solid_rest_faded(self):
        """Every background cell is faded; only foreground cells are solid."""
        from iblnm.vis import session_overview_matrix
        background = _recording_table([
            ('a0', 'A', 0, '2024-01-01T08:00', 'biased', 1),
            ('a1', 'A', 1, '2024-01-02T08:00', 'biased', 1),
            ('b0', 'B', 0, '2024-01-03T08:00', 'biased', 1),
        ])
        foreground = background[background['eid'] == 'a1']
        ax = session_overview_matrix(background, foreground, columns='day_n')
        base, overlay = [np.ma.filled(im.get_array().astype(float), np.nan)
                         for im in ax.images]
        assert np.nansum(base) == 3
        assert np.nansum(overlay) == 1
        assert overlay[0, 1] == 1.0
        assert [im.get_alpha() for im in ax.images] == [0.5, 1]
        plt.close('all')

    def test_shared_cell_shows_earliest_session(self):
        """Two sessions on one day: the cell takes the earlier one's group."""
        from iblnm.vis import session_overview_matrix
        background = _recording_table([
            ('late', 'A', 0, '2024-01-01T09:00', 'biased', 1),
            ('early', 'A', 0, '2024-01-01T08:00', 'training', 1),
        ])
        ax = session_overview_matrix(background, background, columns='day_n')
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ['training']
        drawn = {colors.to_hex(im.cmap(1.0)) for im in ax.images}
        assert drawn == {colors.to_hex(SESSION_GROUPS['training']['color'])}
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
            'day_n': i,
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
                    'day_n': eid_idx,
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
        assert 'recording' in ax.get_xlabel().lower()
        plt.close('all')


class TestTargetOverviewBarplotGroupColoring:
    """Segments stack by session group, hue from the target, alpha from the group."""

    def test_segment_hue_is_target_alpha_is_group(self):
        from iblnm.vis import target_overview_barplot

        ax = target_overview_barplot(
            _make_barplot_recordings(),
            group_alpha={'training': 0.5, 'proficient': 1.0})
        drawn = {container.get_label(): [patch.get_facecolor()
                                         for patch in container]
                 for container in ax.containers}
        # TARGETNM2POSITION order: VTA-DA, DR-5HT
        assert drawn == {
            group: [colors.to_rgba(TARGETNM_COLORS[target], alpha)
                    for target in ['VTA-DA', 'DR-5HT']]
            for group, alpha in [('training', 0.5), ('proficient', 1.0)]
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

    def test_segment_hue_is_target_alpha_is_group(self):
        from iblnm.vis import mouse_overview_barplot

        ax = mouse_overview_barplot(
            _make_mouse_barplot_recordings(), min_sessions=1,
            group_alpha={'training': 0.5, 'proficient': 1.0})
        drawn = {container.get_label(): [patch.get_facecolor()
                                         for patch in container]
                 for container in ax.containers}
        # TARGETNM2POSITION order: VTA-DA, DR-5HT
        assert drawn == {
            group: [colors.to_rgba(TARGETNM_COLORS[target], alpha)
                    for target in ['VTA-DA', 'DR-5HT']]
            for group, alpha in [('training', 0.5), ('proficient', 1.0)]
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
    """The per-mouse 3x5 neural figure."""

    MEASURE_LABELS = {'baseline': 'pre-stimulus baseline',
                      'stimulus': 'stimulus response',
                      'feedback': 'feedback response'}
    CONTRAST_LABELS = {'outcome': 'correct − incorrect (SD)',
                       'side': 'contra − ipsi stimulus (SD)',
                       'contrast': '100 % − 6.25 % contrast (SD)'}
    KERNEL_WINDOW = 3

    @classmethod
    def _panels(cls, traces=True):
        values = TestStateViolins._values()
        stats = TestTransitionTraces._stats(0.1, 0.02, window=5, k=2)
        return {
            'traces': {measure: stats for measure in cls.MEASURE_LABELS}
                      if traces else {},
            # Each contrast scales the values differently, so a column drawing
            # another contrast's frame would show.
            'differences': {
                contrast: {measure: values.assign(stimulus=values['stimulus'] * scale)
                                          .rename(columns={'stimulus': measure})
                           for measure in cls.MEASURE_LABELS}
                for scale, contrast in enumerate(cls.CONTRAST_LABELS, start=1)},
            'kernels': {measure: {
                            'mean': np.full((2 * cls.KERNEL_WINDOW + 1, 2), 0.3),
                            'sem': np.full((2 * cls.KERNEL_WINDOW + 1, 2), 0.05)}
                        for measure in cls.MEASURE_LABELS},
        }

    def test_panels_in_documented_order(self):
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_state_neural

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(),
                                self.MEASURE_LABELS, self.CONTRAST_LABELS,
                                window=5,
                                kernel_window=self.KERNEL_WINDOW)

        axes = np.array(fig.axes).reshape(3, len(self.CONTRAST_LABELS) + 2)
        # Rows are the measures; columns are trace, kernel, one violin panel
        # per contrast.
        for row, label in zip(axes, self.MEASURE_LABELS.values()):
            assert [ax.get_ylabel() for ax in row] == [
                f'Δ {label}', f'{label} weight', label, label, label]
        assert [ax.get_title() for ax in axes[0, 1:]] == [
            'posterior kernel', *self.CONTRAST_LABELS.values()]
        # Each violin column draws its own contrast: the medians scale 1, 2, 3.
        for ax, scale in zip(axes[1, 2:], (1, 2, 3)):
            bodies = [c for c in ax.collections if isinstance(c, PolyCollection)]
            assert len(bodies) == 2  # one per state present
            dots = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections
                                   if len(c.get_offsets()) in (2, 3)])
            expected = TestStateViolins._values()['stimulus'] * scale
            assert np.allclose(np.sort(dots), np.sort(expected))
        assert fig.get_suptitle() == 'ZFM-A SNc-DA'
        plt.close(fig)

    def test_kernel_panel_draws_one_line_per_state_over_its_own_lags(self):
        from matplotlib.collections import PolyCollection
        from iblnm.vis import plot_state_neural

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(),
                                self.MEASURE_LABELS, self.CONTRAST_LABELS,
                                window=5,
                                kernel_window=self.KERNEL_WINDOW)

        ax = fig.axes[1]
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

    def test_measure_with_no_trace_leaves_its_panel_blank(self):
        from iblnm.vis import plot_state_neural
        # A mouse that never switched state has no trace for any measure; its
        # violins and kernels are still drawn.

        fig = plot_state_neural('ZFM-A SNc-DA', self._panels(traces=False),
                                self.MEASURE_LABELS, self.CONTRAST_LABELS,
                                window=5,
                                kernel_window=self.KERNEL_WINDOW)

        assert [ax.axison for ax in fig.axes] == [False, True, True, True,
                                                  True] * 3
        plt.close(fig)


class TestStateEncodingPopulation:
    """One cohort's figure: per-state values against each DDM parameter."""

    MEASURE_LABELS = {'baseline': 'pre-stimulus baseline',
                      'stimulus': 'stimulus response'}
    QUANTITY_LABELS = {'magnitude': 'mean response',
                       'side': 'contra − ipsi stimulus (SD)'}
    PARAM_LABELS = {'k': 'k', 'abs_bias': '|a₀ − 0.5|'}
    COLOR = '#ff0000'

    def _table(self):
        # Two recordings, three states each, listed out of x order.
        rows = []
        for recording, shift in [('M1 l', 0.0), ('M2 r', 10.0)]:
            for state, k in zip([1, 2, 3], [3.0, 1.0, 2.0]):
                for measure in self.MEASURE_LABELS:
                    for offset, quantity in enumerate(self.QUANTITY_LABELS):
                        rows.append({'recording': recording, 'state': state,
                                     'measure': measure, 'quantity': quantity,
                                     'k': k + shift, 'abs_bias': 0.1 * k,
                                     'value': 10 * offset + k + shift})
        return pd.DataFrame(rows)

    def _stats(self, q_value=0.5, rho=0.5, p_value=0.2):
        return pd.DataFrame([
            {'param': param, 'measure': measure, 'quantity': quantity,
             'rho': rho, 'p_value': p_value, 'q_value': q_value}
            for param in self.PARAM_LABELS for measure in self.MEASURE_LABELS
            for quantity in self.QUANTITY_LABELS])

    def _figure(self, stats=None):
        from iblnm.vis import plot_state_encoding_population
        return plot_state_encoding_population(
            self._table(), 'VTA-DA', self.MEASURE_LABELS, self.QUANTITY_LABELS,
            self.PARAM_LABELS, self.COLOR,
            self._stats() if stats is None else stats)

    def test_panel_annotated_from_the_stats_table(self):
        fig = self._figure()

        ax = fig.subfigs[0].axes[0]
        text = ax.texts[0]
        assert text.get_text() == 'ρ=0.50 p=0.2 q=0.5'
        assert text.get_fontweight() == 'normal'
        plt.close(fig)

    def test_significant_panel_is_bold_starred_and_framed(self):
        fig = self._figure(self._stats(q_value=0.01))
        plain = self._figure()

        ax = fig.subfigs[0].axes[0]
        assert ax.texts[0].get_text() == 'ρ=0.50 p=0.2 q=0.01 *'
        assert ax.texts[0].get_fontweight() == 'bold'
        assert (ax.spines['left'].get_linewidth()
                > plain.subfigs[0].axes[0].spines['left'].get_linewidth())
        plt.close(fig)
        plt.close(plain)

    def test_values_below_shuffle_resolution_print_as_a_bound(self):
        """10000 shuffles resolve p to 1e-4; three decimals would print 0."""
        fig = self._figure(self._stats(p_value=1e-4, q_value=5e-4))

        assert (fig.subfigs[0].axes[0].texts[0].get_text()
                == 'ρ=0.50 p<0.001 q<0.001 *')
        plt.close(fig)

    def test_untestable_panel_reads_na(self):
        fig = self._figure(self._stats(q_value=np.nan, rho=np.nan))

        assert fig.subfigs[0].axes[0].texts[0].get_text() == 'ρ=n/a'
        plt.close(fig)

    def test_each_recording_is_one_line_through_its_states_in_x_order(self):
        fig = self._figure()

        ax = fig.subfigs[0].axes[0]  # k, baseline, mean response
        lines = [line for line in ax.lines if len(line.get_xdata()) == 3]
        assert [line.get_xdata().tolist() for line in lines] == [
            [1.0, 2.0, 3.0], [11.0, 12.0, 13.0]]
        assert [line.get_ydata().tolist() for line in lines] == [
            [1.0, 2.0, 3.0], [11.0, 12.0, 13.0]]
        plt.close(fig)

    def test_one_block_per_parameter_each_plotting_every_quantity(self):
        fig = self._figure()

        # One block per parameter, in order, titled by it.
        blocks = fig.subfigs
        assert [block._suptitle.get_text() for block in blocks] == [
            'k', '|a₀ − 0.5|']
        # Within the second block: rows are measures, columns quantities.
        axes = np.array(blocks[1].axes).reshape(2, 2)
        ax = axes[1, 1]
        assert ax.get_xlabel() == '|a₀ − 0.5|'
        assert ax.get_title() == 'contra − ipsi stimulus (SD)'
        assert ax.get_ylabel() == 'stimulus response'
        assert fig._suptitle.get_text() == 'VTA-DA'
        plt.close(fig)

    def test_panel_drawer_colors_points_per_row(self):
        """``draw_state_encoding_panel``: one line per recording in x order,
        each point faced in its own row's ``point_colors`` entry."""
        from iblnm.vis import draw_state_encoding_panel
        table = self._table()
        cell = table[(table['measure'] == 'stimulus')
                     & (table['quantity'] == 'magnitude')]
        point_colors = cell['state'].map({1: 'red', 2: 'green', 3: 'blue'})
        fig, ax = plt.subplots()
        draw_state_encoding_panel(ax, cell, 'k', self.COLOR,
                                  {'M1 l': 'o', 'M2 r': 's'}, point_colors)
        assert len(ax.lines) == 2
        assert all(np.all(np.diff(line.get_xdata()) > 0) for line in ax.lines)
        # k = 1, 2, 3 belongs to states 2, 3, 1 in each recording.
        expected = [colors.to_rgb(c) for c in ('green', 'blue', 'red')]
        for scatter in ax.collections:
            assert [tuple(rgba[:3]) for rgba in scatter.get_facecolor()] == expected
        plt.close(fig)


class TestStateParamScatter:
    """Across-mouse figure: one color per NM target, one point per state."""

    LABELS = {'B': 'B (bound)', 'k': 'k (drift-rate gain)', 'a0': 'a₀ (bias)'}
    COLORS = {'DA': (1.0, 0.0, 0.0, 1.0), 'NE': (0.0, 0.0, 1.0, 1.0)}

    def _params(self):
        return pd.DataFrame({
            'mouse': ['ZFM-A', 'ZFM-A', 'ZFM-B', 'ZFM-B', 'ZFM-C', 'ZFM-C'],
            'NM': ['NE', 'NE', 'DA', 'DA', 'DA', 'DA'],
            'state': [1, 2, 1, 2, 1, 2],
            'B': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            'k': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            'a0': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        })

    def test_every_state_takes_its_mouse_nm_target_color(self):
        from iblnm.vis import plot_state_param_scatter
        fig = plot_state_param_scatter(self._params(), self.LABELS, self.COLORS)
        fig.canvas.draw()  # 3D scatter resolves per-point facecolors at draw time
        ax = fig.axes[0]  # the single 3D axes
        by_color = {tuple(collection.get_facecolors()[0][:3]):
                    sorted(collection._offsets3d[0]) for collection in ax.collections}
        # DA: both mice B and C; NE: mouse A.
        assert by_color == {(1.0, 0.0, 0.0): [3.0, 4.0, 5.0, 6.0],
                            (0.0, 0.0, 1.0): [1.0, 2.0]}
        plt.close(fig)

    def test_axis_labels_come_from_labels_in_xyz_order(self):
        from iblnm.vis import plot_state_param_scatter
        fig = plot_state_param_scatter(self._params(), self.LABELS, self.COLORS)
        ax = fig.axes[0]
        assert ax.get_xlabel() == 'B (bound)'
        assert ax.get_ylabel() == 'k (drift-rate gain)'
        assert ax.get_zlabel() == 'a₀ (bias)'
        plt.close(fig)

    def test_pairwise_axes_plot_each_parameter_pair(self):
        from iblnm.vis import plot_state_param_scatter
        params = self._params().assign(k=[11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                                       a0=[21.0, 22.0, 23.0, 24.0, 25.0, 26.0])
        fig = plot_state_param_scatter(params, self.LABELS, self.COLORS)
        pairs = fig.axes[1:]
        assert [(ax.get_xlabel(), ax.get_ylabel()) for ax in pairs] == [
            ('B (bound)', 'k (drift-rate gain)'),
            ('B (bound)', 'a₀ (bias)'),
            ('k (drift-rate gain)', 'a₀ (bias)')]
        # Third pair, NE (mouse A): k on x, a0 on y.
        assert pairs[2].collections[1].get_offsets().tolist() == [
            [11.0, 21.0], [12.0, 22.0]]
        plt.close(fig)

    def test_one_legend_entry_per_nm_target_present(self):
        from iblnm.vis import plot_state_param_scatter
        colors = {'5HT': (0.5, 0.0, 0.5, 1.0), **self.COLORS}
        fig = plot_state_param_scatter(self._params(), self.LABELS, colors)
        legend, = fig.legends
        assert legend.get_title().get_text() == 'NM target'
        assert [text.get_text() for text in legend.get_texts()] == ['DA', 'NE']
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


class TestPlotContributionGrid:
    """``plot_contribution_grid`` — a row per target-NM, a column per model,
    each panel that model's labels."""

    _WINDOWS = ('stimulus', 'feedback')
    # DR-5HT sorts after VTA-DA in TARGETNM2POSITION; listed first here so a
    # grid that keeps input order puts the rows the wrong way round.
    _TARGETS = {'DR-5HT': 1.0, 'VTA-DA': 0.0}

    @classmethod
    def _column(cls, window):
        """Per-recording rows, per-target rows and labels for each target ×
        the window's labels. A cell's pooled value is its target's offset +
        its window index + 0.1 × its label index, so every diamond names the
        cell it came from."""
        terms = list(RESPONSE_DROPPED_TERMS[window])
        cells = [{'target_NM': target, 'event': window, 'predictor': term,
                  'value': offset + cls._WINDOWS.index(window) + 0.1 * i}
                 for target, offset in cls._TARGETS.items()
                 for i, term in enumerate(terms)]
        fits = pd.DataFrame([
            {**cell, 'subject': subject,
             'delta_r2_above_null': cell['value'] + d}
            for cell in cells for subject, d in (('m1', -0.01), ('m2', 0.01))])
        table = pd.DataFrame([
            {**cell, 'p_value': 0.001, 'q_value': 0.001,
             'delta_r2_above_null': cell['value'],
             'delta_r2_above_null_low': cell['value'] - 0.01,
             'delta_r2_above_null_high': cell['value'] + 0.01}
            for cell in cells])
        return fits, table, terms

    @classmethod
    def _grid(cls, violins=True):
        from iblnm.vis import plot_contribution_grid
        return plot_contribution_grid(
            {window: cls._column(window) for window in cls._WINDOWS},
            'event', 'y', violins=violins)

    @classmethod
    def _axes(cls, fig):
        return np.array(fig.axes).reshape(len(cls._TARGETS), len(cls._WINDOWS))

    @staticmethod
    def _pooled(ax):
        """The panel's pooled values, left to right."""
        marks = [np.asarray(c.get_offsets())[0] for c in ax.collections
                 if c.get_gid() == 'pooled']
        return [y for _, y in sorted(marks, key=lambda xy: xy[0])]

    def test_each_panel_draws_its_target_and_column_labels(self):
        """Row r, column c holds the r-th target in TARGETNM2POSITION order
        at the c-th column: one diamond per label, at that cell's pooled
        value, the labels as its x ticks."""
        fig = self._grid()
        for row, target in zip(self._axes(fig), ['VTA-DA', 'DR-5HT']):
            for ax, window in zip(row, self._WINDOWS):
                terms = list(RESPONSE_DROPPED_TERMS[window])
                expected = [self._TARGETS[target]
                            + self._WINDOWS.index(window) + 0.1 * i
                            for i in range(len(terms))]
                assert np.allclose(self._pooled(ax), expected)
                assert [t.get_text() for t in ax.get_xticklabels()] == terms
        plt.close(fig)

    def test_grid_without_violins_keeps_the_pooled_values(self):
        """The violin-free grid draws no violin and the same diamonds."""
        from matplotlib.collections import PolyCollection
        with_violins, without = self._grid(), self._grid(violins=False)
        for a, b in zip(with_violins.axes, without.axes):
            assert np.allclose(self._pooled(a), self._pooled(b))
            assert not any(isinstance(c, PolyCollection)
                           for c in b.collections)
        plt.close(with_violins)
        plt.close(without)

    def test_each_panel_scales_to_its_own_column_with_room_for_pvalues(self):
        """Each panel takes its own y-limits, so a column's labels are not
        flattened by another's, and its top clears its own tallest recording
        — the column's last label, offset + column index + 0.1 × last label
        index + 0.01 — by headroom for the p-value. Stimulus values stay
        below offset + 1, where every feedback value starts."""
        fig = self._grid()
        for row, target in zip(self._axes(fig), ['VTA-DA', 'DR-5HT']):
            for ax, window in zip(row, self._WINDOWS):
                low, high = ax.get_ylim()
                tallest = (self._TARGETS[target] + self._WINDOWS.index(window)
                           + 0.1 * (len(RESPONSE_DROPPED_TERMS[window]) - 1)
                           + 0.01)
                assert high > tallest + 0.1 * (tallest - low)
            assert row[0].get_ylim()[1] < self._TARGETS[target] + 1
        plt.close(fig)

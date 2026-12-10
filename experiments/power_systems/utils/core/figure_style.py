#!/usr/bin/env python3
"""Shared box/bubble plotting style; case definitions are supplied by the protocol loader."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_result_support import CASES, COLORS, METHOD_ORDER, TIME_FIELDS, TIME_SCOPE, write_csv




def display_method(method):
    return 'SEEK' if method == 'HANDI' else method


def label(spec):
    case, machines, dt, _ = spec
    return f'{machines} machines ({case}) | dt = {dt:g} s | T = {20*dt:g} s'


def select(rows, case, method=None):
    return [r for r in rows if r['case'] == case and (method is None or r['Method'] == method)]


def legend_handles():
    return [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], label=display_method(m)) for m in METHOD_ORDER]


def style(ax):
    ax.set_yscale('log')
    ax.grid(axis='y', alpha=.22, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylabel('Test trajectory MSE')


def missing(ax, spec):
    ax.set_facecolor('#f4f4f4')
    ax.set_title(label(spec), fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(.5, .54, 'Missing: six methods × 10 runs', ha='center', va='center',
            fontsize=13, transform=ax.transAxes)
    ax.text(.5, .39, 'No completed six-method ten-run results.\nNo other dt is substituted.',
            ha='center', va='center', fontsize=10, color='#555555', transform=ax.transAxes)


def save(fig, folder, stem, files):
    # Move text only when labels collide. Never move measured data coordinates.
    for ax in fig.axes:
        annotations = getattr(ax, '_bubble_annotations', [])
        accepted = []
        for annotation in annotations:
            for attempt in range(14):
                fig.canvas.draw()
                box = annotation.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
                overlaps = any(box.overlaps(other) for other in accepted)
                outside_y = box.y0 < ax.bbox.y0 + 2 or box.y1 > ax.bbox.y1 - 2
                outside_x = box.x0 < ax.bbox.x0 + 2 or box.x1 > ax.bbox.x1 - 2
                if not overlaps and not outside_y and not outside_x:
                    break
                x, y = annotation.get_position()
                if outside_x:
                    x += 13 if box.x0 < ax.bbox.x0 + 2 else -13
                if overlaps or outside_y:
                    y += 13 if overlaps or box.y0 < ax.bbox.y0 + 2 else -13
                annotation.set_position((x, y))
            accepted.append(box.expanded(1.06, 1.12))
    for extension in ('png', 'pdf'):
        path = folder / f'{stem}.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        files.append(str(path))
    plt.close(fig)


def box_panel(ax, rows, spec, summary):
    case = spec[0]
    style(ax)
    ax.set_title(label(spec), fontsize=11, pad=25)
    ax.set_xlim(-.6, 5.6)
    ax.set_xticks(range(6), [display_method(m) for m in METHOD_ORDER], fontsize=10)
    for i, method in enumerate(METHOD_ORDER):
        group = select(rows, case, method)
        finite = np.array([r['MSE'] for r in group if math.isfinite(r['MSE'])])
        positive = finite[finite > 0]
        if len(positive):
            ax.boxplot([finite], positions=[i], widths=.52, patch_artist=True,
                manage_ticks=False, whis=1.5, showfliers=True,
                flierprops=dict(marker='o', markersize=4, markerfacecolor='none', markeredgecolor='#555555', markeredgewidth=.8),
                boxprops=dict(facecolor=COLORS[method], edgecolor='#333333', linewidth=1.2, alpha=1),
                whiskerprops=dict(color='#444444', linewidth=1.1),
                capprops=dict(color='#444444', linewidth=1.1),
                medianprops=dict(color='#222222', linewidth=1.8))
            offsets = np.linspace(-.14, .14, len(positive))
            ax.scatter(i + offsets, positive, c=COLORS[method], s=16, edgecolors='#333333',
                       linewidths=.35, alpha=.8, zorder=4)
        item = next(s for s in summary if s['case'] == case and s['Method'] == method)
        text = f'{len(finite)}/10 finite'
        if math.isinf(item['MSE_median_all_10']):
            text += '\nmedian10 = inf'
        elif len(finite) < 10:
            text += f'\n{10-len(finite)} invalid'
        ax.text(i, 1.018, text, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=8, color=COLORS[method], fontweight='bold')
        if np.any(finite == 0):
            ax.scatter([i], [.015], marker='v', color=COLORS[method], transform=ax.get_xaxis_transform())
            ax.text(i, .025, 'MSE = 0', ha='center', fontsize=7, transform=ax.get_xaxis_transform())
    ax.margins(y=.22)


def draw_boxes(rows, summary, folder, files):
    note = 'Boxes and dots: finite MSE only; nonfinite counts retained above. Seeds 42–51.\n'
    note += 'Training dt and horizons are stated per case; the cases have different dynamics and topology.'
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharey=True)
    for ax, spec in zip(axes.flat, CASES):
        if not select(rows, spec[0]):
            missing(ax, spec)
        else:
            box_panel(ax, rows, spec, summary)
    fig.suptitle('Six-method trajectory MSE | case-specific sampling intervals', fontsize=16, y=.985)
    fig.text(.5, .025, note, ha='center', fontsize=10)
    fig.subplots_adjust(left=.07, right=.98, bottom=.12, top=.84, hspace=.52, wspace=.21)
    save(fig, folder, 'mse_boxplots_4cases_protocol', files)
    for spec in [s for s in CASES if select(rows, s[0])]:
        fig, ax = plt.subplots(figsize=(7, 5))
        box_panel(ax, rows, spec, summary)
        fig.text(.5, .02, 'Boxes/dots: finite runs. Counts and median10 include the original 10 trials.', ha='center', fontsize=9)
        fig.subplots_adjust(bottom=.14, top=.78, left=.1, right=.97)
        save(fig, folder, f'{spec[0]}_dt{str(spec[2]).replace(".", "p")}_mse_boxplot', files)
    # One shared-axis grouped chart, with a reserved fourth-system position.
    fig, ax = plt.subplots(figsize=(17, 7))
    style(ax)
    for c, spec in enumerate(CASES):
        if not select(rows, spec[0]):
            continue
        for j, method in enumerate(METHOD_ORDER):
            group = select(rows, spec[0], method)
            values = [r['MSE'] for r in group if math.isfinite(r['MSE']) and r['MSE'] > 0]
            pos = c * 7 + j
            if values:
                ax.boxplot([values], positions=[pos], widths=.62, manage_ticks=False,
                    patch_artist=True, whis=1.5, showfliers=True,
                flierprops=dict(marker='o', markersize=4, markerfacecolor='none', markeredgecolor='#555555', markeredgewidth=.8),
                    boxprops=dict(facecolor=COLORS[method], edgecolor='#333333', linewidth=1.2, alpha=1),
                    medianprops=dict(color='#222222', linewidth=1.8),
                    whiskerprops=dict(color='#444444', linewidth=1.1), capprops=dict(color='#444444', linewidth=1.1))
                ax.scatter(pos + np.linspace(-.14, .14, len(values)), values,
                           color=COLORS[method], s=16, edgecolor='#333333', linewidth=.3, zorder=4)
            count = sum(math.isfinite(r['MSE']) for r in group)
            stat = next(s for s in summary if s['case'] == spec[0] and s['Method'] == method)
            ax.text(pos, 1.015, f'{count}/10' + ('\nmed=inf' if math.isinf(stat['MSE_median_all_10']) else ''),
                    ha='center', va='bottom', fontsize=8, color=COLORS[method], transform=ax.get_xaxis_transform())
    if not select(rows, 'case39'):
        ax.axvspan(20.5, 26.5, color='#f2f2f2')
        ax.text(23.5, .5, 'case39: missing\n6 methods × 10 runs', ha='center', va='center',
                transform=ax.get_xaxis_transform(), color='#555555')
    for x in (6, 13, 20):
        ax.axvline(x, color='#cccccc', linestyle=':', linewidth=.8)
    ax.set_xlim(-.8, 26.5)
    ax.set_xticks([2.5, 9.5, 16.5, 23.5],
        [f'{m} machines\n({c})\ndt = {d:g} s; T = {20*d:g} s' for c, m, d, _ in CASES])
    ax.margins(y=.2)
    fig.suptitle('MSE across power systems | protocol-specific training dt', fontsize=16, y=.98)
    fig.legend(handles=legend_handles(), loc='upper center', bbox_to_anchor=(.5, .925), ncol=6, frameon=False)
    fig.text(.5, .015, 'Finite-run boxes + individual runs; labels: finite/10. median10 = inf is explicitly marked.\n'
             'dt and horizons are stated per case; compare methods within each case.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, bottom=.22, top=.74)
    save(fig, folder, 'mse_boxplots_grouped_4cases_protocol', files)


def size_scale(rows):
    # Match the dt=0.01 circle-area mapping; one range shared across all four cases.
    # Area in points^2; raw complexity remains unchanged in all exported tables.
    data = np.log10(1 + np.asarray([r['complexity'] for r in rows], dtype=float))
    lower, upper = float(data.min()), float(data.max())
    def area(c):
        fraction = .5 if math.isclose(lower, upper) else (np.log10(1 + np.asarray(c, dtype=float)) - lower) / (upper - lower)
        return 55 + 205 * np.clip(fraction, 0, 1)
    area.settings = dict(encoding='area affine in log10(1+equation complexity)',
                         min_area_pt2=55, max_area_pt2=260,
                         log_complexity_min=lower, log_complexity_max=upper)
    return area


def bubble_panel(ax, rows, summary, spec, median, area):
    case = spec[0]
    style(ax)
    ax.set_xscale('log')
    ax.set_xlabel('Recorded training/search time (s)', labelpad=10)
    ax.set_ylabel('Test trajectory MSE', labelpad=10)
    ax.grid(False)
    ax.spines[['left', 'bottom']].set_linewidth(.85)
    ax.tick_params(which='major', width=.75, length=4)
    ax.tick_params(which='minor', width=.55, length=2)
    ax.set_title(label(spec), fontsize=11, pad=30)
    times = [r['train_seconds'] for r in select(rows, case)]
    ax.set_xlim(min(times) / 1.9, max(times) * 2.0)
    finite = [r['MSE'] for r in select(rows, case) if math.isfinite(r['MSE'])]
    positive = [v for v in finite if v > 0]
    if any(v == 0 for v in finite):
        ax.set_yscale('symlog', linthresh=max(min(positive)/100 if positive else 1e-12, 1e-16))
        ax.set_ylim(0, max(positive)*5 if positive else 1e-10)
    elif positive:
        ax.set_ylim(min(positive)/3, max(positive)*5)
    invalid_items = []
    ax._bubble_annotations = []
    # Direct colored labels beside circles; no connector lines or coordinate jitter.
    offsets = [(1, 1), (1, -1), (1, 1), (1, -1), (-1, 1), (-1, 1)]
    for j, method in enumerate(METHOD_ORDER):
        stat = next(s for s in summary if s['case'] == case and s['Method'] == method)
        group = select(rows, case, method)
        points = [dict(MSE=stat['MSE_median_all_10'], train_seconds=stat['train_seconds_median'],
                       complexity=stat['complexity_median'], seed='median10')] if median else group
        for r in points:
            time, value = r['train_seconds'], r['MSE']
            if not math.isfinite(value):
                invalid_items.append((method, time, r['seed']))
                continue
            if value == 0:
                ax.scatter(time, 0, marker='v', color=COLORS[method])
                ax.annotate(f'{display_method(method)}: MSE=0', (time, 0),
                            fontsize=7, xytext=(5, 5), textcoords='offset points')
                continue
            ax.scatter(time, value, s=area(r['complexity']), color=COLORS[method],
                       alpha=.72 if median else .58, edgecolors=COLORS[method], linewidths=1.2, zorder=4)
            if median:
                gap = math.sqrt(float(area(r['complexity']))) / 2 + 3
                dx, dy = offsets[j]
                annotation = ax.annotate(display_method(method), (time, value), xytext=(dx*gap, dy*gap), textcoords='offset points',
                    fontsize=10, color='#222222', ha='left' if dx > 0 else 'right',
                    va='bottom' if dy > 0 else 'top',
                    bbox=dict(boxstyle='round,pad=.10', facecolor='white', edgecolor='none', alpha=.80))
                ax._bubble_annotations.append(annotation)
        ax.text(j / 6 + 1/12, 1.09, f'{display_method(method)}: {stat["MSE_finite_runs"]}/10 finite',
                transform=ax.transAxes, ha='center', fontsize=7.6, color=COLORS[method])
    ax.margins(y=.32)
    # A categorical strip above the axes, not a fabricated/capped numeric MSE.
    ax.plot([0, 1], [1.025, 1.025], transform=ax.transAxes, color='#cccccc', linewidth=.7, clip_on=False)
    if invalid_items:
        for method, time, seed in invalid_items:
            ax.scatter(time, 1.04, marker='x', s=35, color=COLORS[method],
                       transform=ax.get_xaxis_transform(), clip_on=False, linewidths=1.5)
        ax.text(.005, 1.04, 'Nonfinite MSE ×', fontsize=8, va='center', transform=ax.transAxes)


def draw_bubbles(rows, summary, folder, files):
    plt.rcParams.update({'font.size': 11})
    area = size_scale(rows)
    values = [r['complexity'] for r in rows]
    legend_values = sorted(set(round(v) for v in (min(values), np.median(values), max(values))))
    size_handles = [Line2D([], [], marker='o', linestyle='', color='#666666', markerfacecolor='#bbbbbb',
                           alpha=.65, markersize=math.sqrt(float(area(c))), label=str(c)) for c in legend_values]
    for median in (False, True):
        mode = 'median' if median else 'all_runs'
        subtitle = 'Coordinate-wise medians of all 10 runs; median MSE may be inf.' if median else 'All 10 paired runs per method, seeds 42–51; no coordinate jitter.'
        for spec in [s for s in CASES if select(rows, s[0])]:
            fig, ax = plt.subplots(figsize=(10.5, 7.4))
            bubble_panel(ax, rows, summary, spec, median, area)
            fig.suptitle(subtitle, fontsize=12, y=.98)
            fig.legend(handles=[Line2D([], [], marker='o', linestyle='None', markerfacecolor=COLORS[m], markeredgecolor=COLORS[m], markersize=7, alpha=.8, label=display_method(m)) for m in METHOD_ORDER], loc='upper center', bbox_to_anchor=(.5, .94), ncol=6, frameon=False)
            fig.legend(handles=size_handles, title='Equation complexity (logarithmic circle area)', loc='upper center',
                       bbox_to_anchor=(.5, .875), ncol=3, frameon=False, handletextpad=1.4)
            fig.text(.5, .025, '× above axes = nonfinite MSE, outside the numeric y scale.\n'
                     'Logarithmic circle area: 55–260 pt², matching dt=0.01. Native timing scopes differ.', ha='center', fontsize=9)
            fig.subplots_adjust(left=.1, right=.96, bottom=.15, top=.70)
            save(fig, folder, f'{spec[0]}_dt{str(spec[2]).replace(".", "p")}_mse_time_{mode}', files)
        fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
        for ax, spec in zip(axes.flat, CASES):
            missing(ax, spec) if not select(rows, spec[0]) else bubble_panel(ax, rows, summary, spec, median, area)
        fig.suptitle('MSE versus recorded training/search time | protocol-specific training dt', fontsize=16, y=.99)
        fig.text(.5, .948, subtitle, ha='center', fontsize=11)
        fig.legend(handles=[Line2D([], [], marker='o', linestyle='None', markerfacecolor=COLORS[m], markeredgecolor=COLORS[m], markersize=7, alpha=.8, label=display_method(m)) for m in METHOD_ORDER], loc='upper center', bbox_to_anchor=(.5, .923), ncol=6, frameon=False)
        fig.legend(handles=size_handles, title='Equation complexity (logarithmic area; shared scale)', loc='upper center',
                   bbox_to_anchor=(.5, .883), ncol=3, frameon=False, handletextpad=1.4)
        fig.text(.5, .018, '× above axes = nonfinite MSE, outside the numeric y scale. Native timing scopes differ.\n'
                 'Logarithmic area: 55–260 pt², matching dt=0.01. dt/horizons are stated per case.', ha='center', fontsize=10)
        fig.subplots_adjust(left=.065, right=.975, bottom=.1, top=.74, hspace=.62, wspace=.24)
        save(fig, folder, f'mse_time_{mode}_4cases_protocol', files)


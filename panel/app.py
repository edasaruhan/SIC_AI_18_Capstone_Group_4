"""YouthShield AI — aggregate-only results panel (Submission 6).

Shows only the files of a validated release folder (release.py), exactly as exported and reviewed:
- no filters, no prediction endpoint, no upload, no free input;
- no value is computed, rounded, combined or re-plotted; figures are shown as the reviewed PNG files;
- if any release check fails, nothing is shown.

Run from this folder (so .streamlit/config.toml applies: localhost only, no usage statistics):
    streamlit run app.py
Release folder: environment variable YOUTHSHIELD_PANEL_RELEASE; default ./synthetic_release (synthetic fixture).
First screen (synthetic demo): compact header with the research question and the SYNTHETIC notice, the E1–E4 strip,
the wide ΔMPD forest plot (fixture PNG) and a reading example; detail tables below. The synthetic demo leaves out the
measures that the reports do not share. A real release keeps its original layout; only the visual theme is shared.
"""
import html
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release as rl  # noqa: E402

DEFAULT_FOLDER = Path(__file__).resolve().parent / 'synthetic_release'

LABEL_COLUMNS = {'learner_mpd': ['block', 'family'], 'spearman': ['block', 'family'],
                 'calibration_difference': ['block', 'family'], 'contrast_delta_mpd': ['contrast'],
                 'hgb_train_vs_oof': ['block']}

BLOCK_DESIGN = pd.DataFrame(
    [('E1', 'Demographics'),
     ('E2', 'E1 + gambling behaviour (frequency, products, spending, participation mode)'),
     ('E3', 'E2 + gambling motives and beliefs (GB_A1; not the GRCS)'),
     ('E4', 'E3 + perceived advertising exposure, last 30 days (GB_A2)')],
    columns=['Block', 'Information added at this step']).set_index('Block')

QUESTION = ('Does each added information group (E1 → E2 → E3 → E4) improve the prediction of reported '
            'gambling-related problem indicators beyond the groups before it?')

# Synthetic demo: the release reader still accepts and validates every table and figure, but the demo screens leave
# out the measures that the reports do not share (absolute MPD and its figure, calibration difference, HGB training
# versus out-of-fold deviance). A real release is displayed as before.
EXAMPLE_ROW = 'E4_Poisson_vs_E3_Poisson'
EXAMPLE_LABEL = 'E4 vs E3 · Poisson (main)'

STEPS = [('E1', 'starting set', 'Demographics', 'Starting point for every comparison'),
         ('E2', 'adds to E1', 'Gambling behaviour', 'Frequency, products, spending, participation mode'),
         ('E3', 'adds to E2', 'Motives and beliefs', 'GB_A1 (not the GRCS)'),
         ('E4', 'adds to E3', 'Advertising exposure', 'Perceived, last 30 days (GB_A2)')]

# Layout only: thin lines, generous spacing, one accent. No external fonts, images or scripts.
STYLE = '''<style>
:root{--ys-ink:#14213D;--ys-muted:#5B6475;--ys-line:#DDD8CF;--ys-accent:#0F6E7A;--ys-tint:#E7F1F2;
--ys-surface:#FFFFFF;--ys-warn:#8A1C1C;--ys-warn-bg:#FBEAE8;--ys-warn-line:#E8B9B3;
--ys-serif:'Source Serif','Source Serif 4',Georgia,serif}
.block-container p,.block-container li{font-size:1rem;line-height:1.6}
.block-container{max-width:1200px;padding-top:2.4rem;padding-bottom:4rem}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3,h4{color:var(--ys-ink);letter-spacing:-0.01em}
.ys-head{display:flex;flex-wrap:wrap;gap:1rem 2rem;align-items:flex-start;justify-content:space-between;
padding-bottom:1.3rem;border-bottom:1px solid var(--ys-line)}
.ys-head-main{flex:1 1 560px}
.ys-eyebrow{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--ys-muted);font-weight:600}
.ys-title{font-family:var(--ys-serif);font-size:2.6rem;font-weight:600;color:var(--ys-ink);line-height:1.1;
letter-spacing:-0.015em;margin:.25rem 0 1rem}
.block-container .ys-question{font-size:1.25rem;line-height:1.55;color:var(--ys-ink);max-width:46rem;margin:0}
.ys-question-label{display:block;margin-bottom:.25rem}
.ys-synth{flex:0 1 300px;border:1px solid var(--ys-warn-line);border-left:4px solid var(--ys-warn);
background:var(--ys-warn-bg);color:var(--ys-warn);border-radius:6px;padding:.85rem 1.05rem;font-size:.94rem;
line-height:1.5}
.ys-synth strong{display:block;letter-spacing:.1em;font-size:.82rem;margin-bottom:.15rem}
.ys-section{display:flex;flex-wrap:wrap;align-items:baseline;gap:.25rem .9rem;margin:2.6rem 0 .9rem}
.ys-section-title{font-family:var(--ys-serif);font-size:1.5rem;font-weight:600;color:var(--ys-ink);
letter-spacing:-0.01em;line-height:1.25}
.ys-section span{font-size:.94rem;color:var(--ys-muted)}
.ys-strip{display:flex;flex-wrap:wrap;background:var(--ys-surface);border:1px solid var(--ys-line);
border-radius:8px;overflow:hidden}
.ys-step{flex:1 1 220px;padding:1rem 1.15rem 1.05rem;box-shadow:-1px 0 0 var(--ys-line),0 -1px 0 var(--ys-line)}
.ys-code{font-weight:700;color:var(--ys-accent);font-size:1rem;letter-spacing:.02em}
.ys-code small{font-weight:500;color:var(--ys-muted);font-size:.8rem;margin-left:.4rem;letter-spacing:.02em}
.ys-name{font-weight:600;color:var(--ys-ink);font-size:1.08rem;margin-top:.3rem}
.ys-detail{color:var(--ys-muted);font-size:.92rem;line-height:1.45;margin-top:.2rem}
.ys-note{color:var(--ys-muted);font-size:.92rem;margin-top:.8rem}
div[data-testid="stImage"] img{border:1px solid var(--ys-line);border-radius:8px;background:#fff}
.ys-example{background:var(--ys-surface);border:1px solid var(--ys-line);border-left:4px solid var(--ys-accent);
border-radius:6px;padding:1.05rem 1.3rem;font-size:1.06rem;line-height:1.6;color:var(--ys-ink)}
.ys-example .ys-eyebrow{display:block;margin-bottom:.3rem;color:var(--ys-accent)}
.ys-read{display:flex;flex-wrap:wrap;gap:.6rem 2rem;margin:1rem 0 0 !important;padding:0 !important;list-style:none}
.block-container .ys-read li{flex:1 1 250px;margin:0 !important;font-size:.94rem;line-height:1.5;color:var(--ys-muted);padding-top:.6rem;
border-top:1px solid var(--ys-line)}
.ys-read b{color:var(--ys-ink);font-weight:650;display:block;margin-bottom:.1rem}
.ys-after{display:flex;flex-wrap:wrap;gap:.6rem 2rem;margin:1.5rem 0 1rem;line-height:1.55;
color:var(--ys-ink)}
.block-container .ys-after p{flex:1 1 380px;margin:0;font-size:.97rem}
.ys-after p+p{color:var(--ys-muted)}
.stTabs [data-baseweb="tab-list"]{gap:1.4rem;border-bottom:1px solid var(--ys-line)}
.stTabs [data-baseweb="tab"]{font-weight:600;font-size:.98rem;padding-left:0;padding-right:0}
div[data-testid="stTable"] table{background:var(--ys-surface);border:1px solid var(--ys-line);font-size:.92rem;
font-variant-numeric:tabular-nums}
div[data-testid="stTable"] th{color:var(--ys-muted);font-weight:600}
.ys-table-wrap{overflow-x:auto;background:var(--ys-surface);border:1px solid var(--ys-line);border-radius:8px;
padding:.35rem 1.1rem .5rem}
.ys-table{border-collapse:collapse;width:100%;font-size:.94rem;font-variant-numeric:tabular-nums;color:var(--ys-ink);
border:none;margin:0}
.ys-table th,.ys-table td{border:none;text-align:right;padding:.6rem .75rem;white-space:nowrap}
.ys-table .ys-l{text-align:left}
.ys-table tr{border:none;background:transparent}
.ys-table thead th{font-size:.76rem;letter-spacing:.07em;text-transform:uppercase;color:var(--ys-muted);font-weight:600;
vertical-align:bottom;border-bottom:1px solid var(--ys-line);padding-top:.7rem}
.ys-table thead th.ys-grp{color:var(--ys-ink);font-size:.84rem;letter-spacing:.02em;text-transform:none;
text-align:center;border-bottom:1px solid #9AA1AC;padding-bottom:.4rem}
.ys-table-wrap.ys-compact{width:fit-content;max-width:100%}
.ys-table-wrap.ys-compact .ys-table{width:auto}
.ys-table-wrap.ys-compact th,.ys-table-wrap.ys-compact td{padding-left:1.4rem;padding-right:1.4rem}
.ys-table tbody td{border-bottom:1px solid #EEEAE3}
.ys-table tbody tr:last-child td{border-bottom:none}
.ys-table tbody tr.ys-main td:first-child{box-shadow:inset 3px 0 0 var(--ys-accent);padding-left:1rem}
@media (max-width:640px){.ys-title{font-size:2rem}.block-container .ys-question{font-size:1.1rem}
.ys-section-title{font-size:1.3rem}}
</style>'''


def show_table(rel, name, caption, columns=None):
    t = rel.tables.get(name)
    if t is None:
        st.info('Not part of this release.')
        return
    df = pd.DataFrame(t.rows, columns=list(t.columns))
    if columns is not None:                        # column selection only; cells stay the exported strings
        df = df[columns]
    st.table(df.set_index(LABEL_COLUMNS[name]))    # static
    st.caption(caption)


# Synthetic detail tables, written as a static HTML table: grouped headers, right-aligned numbers and one thin accent
# mark at the start of the main rows. Only header labels and layout change; every cell is the exported text (escaped),
# rows keep the export order, and the MAE table is a column selection of learner_mpd.
REPORT_TABLES = {
    'contrast_delta_mpd': ([('contrast', 'Contrast')],
                           [(None, [('main', 'Main')]),
                            ('ΔMPD', [('delta_mpd', 'Estimate'), ('delta_mpd_ci_low', '95% CI low'),
                                      ('delta_mpd_ci_high', '95% CI high')]),
                            ('By repeat', [('delta_mpd_repeat_1', 'Repeat 1'), ('delta_mpd_repeat_2', 'Repeat 2')])]),
    'spearman': ([('block', 'Block'), ('family', 'Family')],
                 [('Spearman ρ', [('spearman', 'Average'), ('spearman_repeat_1', 'Repeat 1'),
                                  ('spearman_repeat_2', 'Repeat 2')]),
                  (None, [('defined_repeats', 'Defined repeats')])]),
    'learner_mpd': ([('block', 'Block'), ('family', 'Family')],
                    [('MAE', [('mae', 'Estimate'), ('mae_ci_low', '95% CI low'), ('mae_ci_high', '95% CI high')])]),
}


def report_table(rel, name, caption):
    t = rel.tables.get(name)
    if t is None:
        st.info('Not part of this release.')
        return
    labels, groups = REPORT_TABLES[name]
    cols = list(t.columns)
    e = html.escape
    top = ''.join(f'<th rowspan="2" class="ys-l">{e(h)}</th>' for _, h in labels)
    sub = ''
    for g, members in groups:
        if g is None:
            top += ''.join(f'<th rowspan="2">{e(h)}</th>' for _, h in members)
        else:
            top += f'<th colspan="{len(members)}" class="ys-grp">{e(g)}</th>'
            sub += ''.join(f'<th>{e(h)}</th>' for _, h in members)
    body = ''
    for r in t.rows:
        cell = dict(zip(cols, r))
        main = cell.get('main') == 'true'
        body += (f'<tr{" class=ys-main" if main else ""}>'
                 + ''.join(f'<td class="ys-l">{e(cell[c])}</td>' for c, _ in labels)
                 + ''.join(f'<td>{e(cell[c])}</td>' for _, members in groups for c, _ in members) + '</tr>')
    n_cols = len(labels) + sum(len(m) for _, m in groups)
    wrap = 'ys-table-wrap' + (' ys-compact' if n_cols <= 6 else '')
    st.markdown(f'<div class="{wrap}"><table class="ys-table"><thead><tr>{top}</tr><tr>{sub}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)
    st.caption(caption)


def show_figure(rel, name, caption):
    data = rel.figures.get(name)
    if data is None:
        st.info('Not part of this release.')
        return
    st.image(data, caption=caption, width='stretch')


# Attribution shown on the page. Every CSV must also start with an attribution line (release.py, ATTRIBUTION_TOKENS);
# the reader validates that line, and the page shows this fixed text instead of it.
ATTRIBUTION_EN = ('Source data: Farias & Antunes, "National survey on online gambling activities among young people in '
                  'Portugal", OSF, DOI 10.17605/OSF.IO/JEK2T, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). '
                  'The data were modified and processed.')


def attribution(rel):
    st.caption(ATTRIBUTION_EN)


def worked_example(rel):
    """Reading example on one row that is visible in the synthetic plot; cells are quoted as exported."""
    t = rel.tables.get('contrast_delta_mpd')
    if t is None:
        return ''
    row = dict(zip(t.columns, next(r for r in t.rows if r[0] == EXAMPLE_ROW)))
    d, lo, hi = row['delta_mpd'], row['delta_mpd_ci_low'], row['delta_mpd_ci_high']
    if float(lo) > 0:
        reading = 'the whole bar lies right of zero, so in this synthetic example adding E4 reduced the error.'
    elif float(hi) < 0:
        reading = 'the whole bar lies left of zero, so in this synthetic example adding E4 increased the error.'
    else:
        reading = 'the bar crosses zero, so in this synthetic example the difference is not clear.'
    d, lo, hi = (html.escape(v) for v in (d, lo, hi))
    return (f'<div class="ys-example"><span class="ys-eyebrow">Reading example</span>The row '
            f'<b>{EXAMPLE_LABEL}</b> shows ΔMPD = {d} with interval {lo} to {hi}; {reading}</div>')


def section(title, note=''):
    st.markdown(f'<div class="ys-section"><div class="ys-section-title">{title}</div><span>{note}</span></div>', unsafe_allow_html=True)


def synthetic_first_screen(rel):
    st.markdown(
        '<div class="ys-head"><div class="ys-head-main"><div class="ys-eyebrow">Research panel · aggregate results'
        '</div><div class="ys-title">YouthShield AI</div><p class="ys-question"><span class="ys-eyebrow '
        f'ys-question-label">Research question</span>{QUESTION}</p></div>'
        '<div class="ys-synth"><strong>SYNTHETIC DATA</strong>Random values for development. These are not '
        'project results; the real findings are in the Submission 4 and 5 reports.</div></div>',
        unsafe_allow_html=True)
    section('Information groups, added in order', 'each step keeps the groups before it')
    steps = ''.join(f'<div class="ys-step"><div class="ys-code">{c}<small>{rel_}</small></div>'
                    f'<div class="ys-name">{n}</div><div class="ys-detail">{x}</div></div>'
                    for c, rel_, n, x in STEPS)
    st.markdown(f'<div class="ys-strip">{steps}</div><div class="ys-note">Every block uses the same participants, '
                'target and cross-validation folds. Two model families are compared: Poisson regression and '
                'gradient boosting (HGB).</div>', unsafe_allow_html=True)
    section('What each added group changed', 'ΔMPD, one row per block contrast')
    show_figure(rel, 'delta_mpd_forest.png', 'Synthetic fixture figure, drawn in advance from the same rows as the '
                                             'Block contrasts table below; the panel displays it unchanged.')
    st.markdown(
        worked_example(rel)
        + '<ul class="ys-read">'
        '<li><b>Each row</b>compares a block with the block before it, within one model family.</li>'
        '<li><b>ΔMPD</b>= MPD(previous block) − MPD(new block); MPD is the mean Poisson deviance (prediction '
        'error) on held-out folds of the development set.</li>'
        '<li><b>Zero line</b>Right of it: the added block reduced the error. A bar that crosses zero: the '
        'difference is not clear.</li></ul>'
        '<div class="ys-after"><p><b>After the comparison.</b> One model was then selected by a rule fixed in '
        'advance and evaluated once on a separate test set that had not been used before.</p>'
        '<p>Real findings: Submission 4, Table 2 and Figure 1 (ΔMPD), Table 1 (MAE), Table 3 (Spearman); '
        'Submission 5, B4 (test set) and A3 (permutation importance).</p></div>',
        unsafe_allow_html=True)
    attribution(rel)


def first_screen(rel):
    st.markdown('#### Research question')
    st.markdown(f'### {QUESTION}')
    left, right = st.columns([2, 3])
    with left:
        st.markdown('#### Information groups, added in order')
        st.table(BLOCK_DESIGN)
        st.caption('Every block uses the same participants, target and cross-validation folds. Two model families '
                   'are compared: Poisson regression and gradient boosting (HGB).')
    with right:
        st.markdown('#### What each added group changed (ΔMPD)')
        show_figure(rel, 'delta_mpd_forest.png', 'ΔMPD by block contrast; blue rows are the two main Poisson '
                                                 'contrasts (exported figure, unchanged).')
    st.markdown('#### How to read the plot')
    st.markdown('- Each row compares a block with the block before it, within one model family.\n'
                '- ΔMPD = MPD(previous block) − MPD(new block). MPD is the mean Poisson deviance (prediction error) '
                'on held-out folds of the development set.\n'
                '- Right of the dashed zero line: the added block reduced the error. A bar that crosses zero: the '
                'difference is not clear.')
    st.markdown('#### After the comparison')
    st.markdown('One model was then selected by a rule fixed in advance and evaluated once on a separate test set '
                'that had not been used before.')
    st.info('Real findings are in the reports, not in this demo. Submission 4: Table 2 and Figure 1 (ΔMPD), '
            'Table 1 (MAE), Table 3 (Spearman). Submission 5: B4 (test set), A3 (permutation importance).')
    attribution(rel)


def limitations(rel):
    st.markdown(
        '- Quota sample without weights; results describe this sample, not the population.\n'
        '- Self-reported, cross-sectional data; the outcome counts the adult problem items answered 2–4 and is '
        '**not a clinical diagnosis or a validated scale**.\n'
        '- Only aggregate results that passed a per-output disclosure review are shown. No individual data, '
        'predictions or models are available here, and the panel offers no prediction service.\n'
        '- Intervals do not cover refitting, split randomness, model selection or the sampling design. A block '
        'difference compares separately tuned pipelines; it is not a causal effect.')
    st.markdown('#### Release')
    status = 'synthetic fixture' if rel.synthetic else f'approved by {rel.approved_by} on {rel.date}'
    st.markdown(f'Source stage: `{rel.source_stage}` · Status: {status}')
    if not rel.synthetic:                          # the synthetic first screen already ends with the attribution
        attribution(rel)


def main():
    st.set_page_config(page_title='YouthShield AI — aggregate results', layout='wide')
    st.markdown(STYLE, unsafe_allow_html=True)
    folder = Path(os.environ.get('YOUTHSHIELD_PANEL_RELEASE', DEFAULT_FOLDER))
    try:
        rel = rl.load_release(folder)
    except rl.ReleaseError as exc:
        st.error(f'Release not shown ({exc.code}). {exc}')
        st.stop()
        return
    if rel.synthetic:
        synthetic_first_screen(rel)
        section('Details', 'the same synthetic rows as tables')
        tabs = st.tabs(['Block contrasts (table)', 'Rank agreement', 'Error size (MAE)', 'About and limitations'])
        with tabs[0]:
            report_table(rel, 'contrast_delta_mpd', 'The same synthetic values as the plot above, as exported. The '
                                                    'accent mark and Main = true show the two main contrasts '
                                                    '(Poisson E3 vs E2 and E4 vs E3).')
        with tabs[1]:
            report_table(rel, 'spearman', 'Spearman rank correlation per repeat and averaged; Defined repeats is a '
                                          'number of repeats, not of participants.')
        with tabs[2]:
            report_table(rel, 'learner_mpd', 'Out-of-fold MAE with 95% conditional bootstrap interval (MAE columns of '
                                             'the exported table).')
        with tabs[3]:
            limitations(rel)
        return

    st.title('YouthShield AI — aggregate results')
    first_screen(rel)
    st.divider()
    tabs = st.tabs(['Model comparison', 'Block contrasts (table)', 'Rank agreement', 'Diagnostics',
                    'About and limitations'])
    with tabs[0]:
        show_figure(rel, 'mpd_by_block.png', 'MPD by block and family (reviewed export, unchanged).')
        show_table(rel, 'learner_mpd', 'Out-of-fold MPD and MAE with 95% conditional bootstrap intervals and '
                                       'per-repeat MPD. N/A: interval not available.')
    with tabs[1]:
        show_table(rel, 'contrast_delta_mpd', 'Block contrasts. main = true marks the two main contrasts '
                                              '(Poisson E3−E2 and E4−E3).')
    with tabs[2]:
        show_table(rel, 'spearman', 'Spearman rank correlation per repeat and averaged; defined_repeats is a '
                                    'number of repeats, not of participants.')
    with tabs[3]:
        st.markdown('#### Calibration difference')
        show_table(rel, 'calibration_difference', 'Mean prediction minus mean observation, with 95% '
                                                  'conditional intervals.')
        st.markdown('#### HGB training versus out-of-fold deviance')
        show_table(rel, 'hgb_train_vs_oof', 'Descriptive underfit/overfit check; no new candidates.')
    with tabs[4]:
        limitations(rel)


main()

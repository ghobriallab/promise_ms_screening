from pathlib import Path
from tempfile import TemporaryDirectory
from IPython.display import display
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
import seaborn as sns
from lifelines.utils import concordance_index
from lifelines.statistics import pairwise_logrank_test
from lifelines import CoxPHFitter
from scipy.stats import t as tdist, beta
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
import statsmodels.formula.api as smf
from scipy.stats import norm
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
from matplotlib.transforms import blended_transform_factory
from lifelines import AalenJohansenFitter
from itertools import combinations
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import sys
import subprocess
import os
NH_WEIGHT_COLS = ['SDMVSTRA', 'SDMVPSU', 'WTMEC6YR', 'WTMEC6YR_NR', 'WTMEC6YR_NR_PS']
COX_VAR_SPECS = {
    'Age_per10': {'type': 'cont', 'label': 'Age (per 10-year increase)'},
    'major_conc_per01': {'type': 'cont', 'label': 'M-protein concentration (per 0.1 g/L)'},
    'major_conc_per01_z': {'type': 'cont', 'label': 'M-protein concentration (per 0.1 g/L)'},
    'Sex': {'type': 'cat', 'label': 'Sex', 'levels': ['F', 'M'], 'level_labels': {'F': 'Female', 'M': 'Male'}},
    'Risk_Group_v3_rename': {
        'type': 'cat',
        'label': 'Risk Group',
        'levels': ['Controls', 'Black', 'FH_Positive'],
        'level_labels': {'Controls': 'NHR', 'Black': 'B/AA', 'FH_Positive': 'FHBC'},
    },
    'Race_binary': {
        'type': 'cat',
        'label': 'Race',
        'levels': ['non-Black', 'Black'],
        'level_labels': {'non-Black': 'Non-Black', 'Black': 'Black'},
    },
    'hema_fh': {'type': 'cat', 'label': 'Family history of blood cancer', 'levels': ['No', 'Yes']},
}
for iso in ['IgG', 'IgA', 'IgM']:
    COX_VAR_SPECS[f'is_{iso}'] = {
        'type': 'cat',
        'label': 'Isotype',
        'levels': [f'non-{iso}', iso],
        'level_labels': {f'non-{iso}': f'Non-{iso}', iso: iso},
    }
__all__ = [
    '_psu_var',
    '_degf',
    'svy_prop',
    'svy_diff',
    'z_test_weighted_vs_crude',
    'attach_nhanes_weights',
    'build_pcrowd',
    'build_cox_dataset_outcome_from_screen',
    'build_logit_dataset_prior_outcome_to_mgus',
    'plot_stacked_distribution',
    'run_logit_with_units_and_refs',
    'format_p',
    'build_logit_forest_table',
    'plot_forest_hierarchical',
    'make_cox_specs',
    'build_cox_forest_table',
    'plot_forest_strata',
    'draw_risk_table_manual',
    'plot_kaplan_meier',
    'run_cox_analysis_and_format',
    'plot_cif_by_group_panels',
    'cohen_d',
    'plot_violin_with_stats',
    'clean_r_term',
    'r_term_to_py_covariate',
    'run_firth_cox_interaction',
]

def _psu_var(z, strata, psu):
    g = pd.DataFrame({'h': strata, 'c': psu, 'z': z})
    tot = g.groupby(['h', 'c'])['z'].sum().reset_index()
    var = 0.0
    for _, s in tot.groupby('h'):
        nh = len(s)
        if nh > 1:
            var += nh / (nh - 1) * ((s['z'] - s['z'].mean()) ** 2).sum()
    return var

def _degf(w_dom, strata, psu):
    inset = w_dom != 0
    g = pd.DataFrame({'h': strata[inset], 'c': psu[inset]})
    return g.drop_duplicates().shape[0] - g['h'].nunique()

def svy_prop(d, y, domain, weight, strata='SDMVSTRA', psu='SDMVPSU', level=0.95):
    W = d[weight].to_numpy(float)
    Y = np.nan_to_num(d[y].to_numpy(float))
    D = d[domain].to_numpy(bool).astype(float)
    wd = W * D
    p = (wd * Y).sum() / wd.sum()
    z = wd * (Y - p) / wd.sum()
    S, C = (d[strata].to_numpy(), d[psu].to_numpy())
    var = _psu_var(z, S, C)
    df_ = _degf(wd, S, C)
    nobs = int(D.sum())
    a = 1 - level
    if var <= 0 or p <= 0 or p >= 1:
        return dict(p=p, lo=np.nan, hi=np.nan, se=np.sqrt(max(var, 0)), n=nobs, degf=df_)
    neff = p * (1 - p) / var * (tdist.ppf(a / 2, nobs - 1) / tdist.ppf(a / 2, df_)) ** 2
    lo = beta.ppf(a / 2, neff * p, neff * (1 - p) + 1)
    hi = beta.ppf(1 - a / 2, neff * p + 1, neff * (1 - p))
    return dict(p=p, lo=lo, hi=hi, se=np.sqrt(var), n=nobs, degf=df_)

def svy_diff(d, y, dom_a, dom_b, weight, strata='SDMVSTRA', psu='SDMVPSU'):
    W = d[weight].to_numpy(float)
    Y = np.nan_to_num(d[y].to_numpy(float))
    zs, ps = ([], [])
    for dom in (dom_a, dom_b):
        wd = W * d[dom].to_numpy(bool)
        p = (wd * Y).sum() / wd.sum()
        zs.append(wd * (Y - p) / wd.sum())
        ps.append(p)
    S, C = (d[strata].to_numpy(), d[psu].to_numpy())
    var = _psu_var(zs[0] - zs[1], S, C)
    df_ = _degf(W * (d[dom_a].to_numpy(bool) | d[dom_b].to_numpy(bool)), S, C)
    diff = ps[0] - ps[1]
    tstat = diff / np.sqrt(var)
    return dict(
        p_a=ps[0],
        p_b=ps[1],
        diff=diff,
        se=np.sqrt(var),
        t=tstat,
        degf=df_,
        p_value=2 * tdist.sf(abs(tstat), df_),
    )

def z_test_weighted_vs_crude(p_w, se_w, k, n):
    from scipy.stats import norm
    p_c = k / n
    se_c = np.sqrt(p_c * (1 - p_c) / n)
    z = (p_w - p_c) / np.sqrt(se_w ** 2 + se_c ** 2)
    return 2 * norm.sf(abs(z))

def attach_nhanes_weights(df, weights_xlsx=None, id_col='Study_ID', source_col='source_dataset'):
    out = df.copy()
    is_nh = out[source_col].eq('NHANES').to_numpy()
    if not all((c in out.columns for c in NH_WEIGHT_COLS)):
        if weights_xlsx is None:
            raise ValueError('Weight columns not found; pass weights_xlsx.')
        w = pd.read_excel(weights_xlsx)[[id_col] + NH_WEIGHT_COLS].copy()
        w[id_col] = pd.to_numeric(w[id_col], errors='coerce')
        lut = w.drop_duplicates(id_col).set_index(id_col)
        key = pd.to_numeric(out[id_col], errors='coerce')
        for c in NH_WEIGHT_COLS:
            out[c] = np.nan
            out.loc[is_nh, c] = key[is_nh].map(lut[c]).values
    for c in ['WTMEC6YR', 'WTMEC6YR_NR', 'WTMEC6YR_NR_PS']:
        out.loc[~is_nh, c] = 1.0
    out.loc[~is_nh, 'SDMVSTRA'] = -1
    out.loc[~is_nh, 'SDMVPSU'] = np.arange((~is_nh).sum())
    miss = is_nh & out['WTMEC6YR'].isna().to_numpy()
    if miss.any():
        print(f'[attach_nhanes_weights] {miss.sum()} NHANES rows without weights')
    return out

def plot_stacked_distribution(
    plot_data,
    groups,
    order,
    color_map,
    n_totals,
    group_label_dict,
    ylabel='Percentage (%)',
    legend_title=None,
    n_label='N',
    weighted_group='General Population',
    small=9.0,
    figsize=(7.2, 6.0),
    legend_y=-0.2,
    save=None,
):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(groups))
    w = 0.55
    bottom = np.zeros(len(groups))
    for cat in order:
        vals = np.array([float(plot_data.loc[cat, f'{g}_percent']) for g in groups])
        cnts = [int(plot_data.loc[cat, f'{g}_count']) for g in groups]
        ax.bar(x, vals, w, bottom=bottom, color=color_map[cat], edgecolor='black', lw=1, zorder=3)
        for i, v in enumerate(vals):
            if v <= 0:
                continue
            yc = bottom[i] + v / 2
            txt = f'{v:.1f}%\n({cnts[i]:,})'
            if v >= small:
                ax.text(x[i], yc, txt, ha='center', va='center', fontsize=9, zorder=4)
            else:
                ax.annotate(
                    txt,
                    xy=(x[i] + w / 2, yc),
                    xytext=(x[i] + w / 2 + 0.1, yc),
                    ha='left',
                    va='center',
                    fontsize=8.5,
                    zorder=4,
                    arrowprops=dict(arrowstyle='-', color='black', lw=0.7),
                )
        bottom += vals
    ticks = []
    for g in groups:
        lab = f'{group_label_dict.get(g, g)}\n({n_label}={n_totals[g]:,})'
        if g == weighted_group:
            lab += '\nsurvey-weighted'
        ticks.append(lab)
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=10.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 102)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    handles = [mpatches.Patch(facecolor=color_map[c], edgecolor='black', label=c) for c in order]
    ax.legend(
        handles=handles,
        title=legend_title,
        loc='upper center',
        bbox_to_anchor=(0.5, legend_y),
        ncol=len(order),
        frameon=True,
        fontsize=10,
        title_fontsize=10.5,
    )
    plt.subplots_adjust(bottom=0.3)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

def run_logit_with_units_and_refs(
    df,
    outcome: str,
    continuous_units: dict,
    categorical_refs: dict,
    drop_na=True,
    print_counts=True,
    compute_auc=True,
):
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from sklearn.metrics import roc_auc_score
    data = df.copy()
    data[outcome] = pd.to_numeric(data[outcome], errors='coerce')
    cont_terms_formula = []
    cont_terms_data = []
    pretty_cont_labels = {}
    for var, unit in continuous_units.items():
        data[var] = pd.to_numeric(data[var], errors='coerce')
        scaled = f'{var}_per_{unit}'
        data[scaled] = data[var] / float(unit)
        cont_terms_formula.append(f'Q("{scaled}")')
        cont_terms_data.append(scaled)
        pretty_cont_labels[scaled] = f'{var} (per {unit})'
    cat_terms = []
    for var, ref in categorical_refs.items():
        data[var] = data[var].astype('category')
        if ref not in list(data[var].cat.categories):
            raise ValueError(f"[{var}] no ref '{ref}'. current: {list(data[var].cat.categories)}")
        cats = [ref] + [c for c in data[var].cat.categories if c != ref]
        data[var] = data[var].cat.set_categories(cats, ordered=True)
        cat_terms.append(f'C(Q("{var}"), Treatment(reference="{ref}"))')
    rhs_terms = cont_terms_formula + cat_terms
    if not rhs_terms:
        raise ValueError('No variables. fill out continuous_units or categorical_refs')
    formula = f'{outcome} ~ ' + ' + '.join(rhs_terms)
    needed_cols = [outcome] + cont_terms_data + list(categorical_refs.keys())
    data_model = data[needed_cols].dropna(axis=0) if drop_na else data.copy()
    if data_model.empty:
        raise ValueError('No rows left after NA filtering.')
    if data_model[outcome].nunique() < 2:
        raise ValueError(f"Outcome '{outcome}' has fewer than 2 classes after filtering.")
    total_n = len(data_model)
    total_events = int(data_model[outcome].sum())
    total_nonevents = int((data_model[outcome] == 0).sum())
    if print_counts:
        print(f'Total N used: {total_n}')
        print(f'Total events: {total_events}')
        print(f'Total non-events: {total_nonevents}')
        print(f'Event rate: {total_events / total_n:.4f}')
        if 'group' in data_model.columns:
            group_counts = data_model.groupby('group', dropna=False)[outcome].agg(
                N='count',
                Events='sum',
                Non_events=lambda x: (x == 0).sum(),
                Event_rate='mean',
            ).reset_index()
            print('\nEvent counts by group:')
            display(group_counts)
    model = smf.logit(formula=formula, data=data_model).fit(disp=0)
    auc = np.nan
    if compute_auc:
        pred_prob = model.predict(data_model)
        try:
            auc = roc_auc_score(data_model[outcome], pred_prob)
            print(f'AUC: {auc:.4f}')
        except Exception as e:
            print(f'[WARNING] Failed to compute AUC: {e}')
            pred_prob = None
    else:
        pred_prob = None
    summ = model.summary2().tables[1].copy()
    summ['OR'] = np.exp(summ['Coef.'])
    summ['L_CI'] = np.exp(summ['[0.025'])
    summ['U_CI'] = np.exp(summ['0.975]'])
    summ.rename(columns={'P>|z|': 'p_value'}, inplace=True)
    pretty_index = []
    meta = {}
    for idx in summ.index:
        idx_key = idx
        if idx.startswith('Q("') and idx.endswith('")'):
            idx_key = idx[3:-2]
        if idx_key in pretty_cont_labels:
            label = pretty_cont_labels[idx_key]
            pretty_index.append(label)
            meta[label] = {'type': 'cont'}
        elif idx.startswith('C('):
            var_raw = idx.split('(')[2].split(',')[0]
            if var_raw.startswith('"') and var_raw.endswith('")'):
                var = var_raw[1:-2]
            else:
                var = var_raw
            level = idx.split(']')[0].split('[T.')[-1]
            ref = categorical_refs[var]
            label = f'{var}: {level} (ref={ref})'
            pretty_index.append(label)
            meta[label] = {'type': 'cat', 'var': var, 'level': level, 'ref': ref}
        else:
            pretty_index.append(idx)
            meta[idx] = {'type': 'other'}
    summ.index = pretty_index
    summ = summ[~summ.index.str.contains('const', case=False, regex=False)]
    N_total = len(data_model)
    N_used_list, N_used_ref_list, n_case_list, n_case_ref_list = ([], [], [], [])
    for lbl in summ.index:
        info = meta.get(lbl, {'type': 'other'})
        if info['type'] == 'cat':
            var, level, ref = (info['var'], info['level'], info['ref'])
            N_used_ref_list.append(int((data_model[var] == ref).sum()))
            N_used_list.append(int((data_model[var] == level).sum()))
            n_case_list.append(int(data_model.loc[data_model[var] == level, outcome].sum()))
            n_case_ref_list.append(int(data_model.loc[data_model[var] == ref, outcome].sum()))
        else:
            N_used_list.append(N_total)
            N_used_ref_list.append(np.nan)
            n_case_list.append(total_events)
            n_case_ref_list.append(np.nan)
    result = summ[['OR', 'L_CI', 'U_CI', 'p_value']].copy()
    result.insert(0, 'N_used_ref', N_used_ref_list)
    result.insert(1, 'N_used', N_used_list)
    result.insert(2, 'n_case', n_case_list)
    result.insert(3, 'n_case_ref', n_case_ref_list)
    result['OR (95% CI)'] = result.apply(lambda r: f"{r['OR']:.2f} ({r['L_CI']:.2f}, {r['U_CI']:.2f})", axis=1)
    result['p_value'] = result['p_value'].apply(lambda x: '{:.2e}'.format(x) if pd.notnull(x) else x)
    return {
        'model': model,
        'formula': formula,
        'N_total': N_total,
        'N_events': total_events,
        'N_non_events': total_nonevents,
        'AUC': auc,
        'pred_prob': pred_prob,
        'group_event_counts': group_counts if 'group' in data_model.columns and print_counts else None,
        'table': result,
    }

def format_p(p):
    try:
        pf = float(p)
        if np.isnan(pf):
            return ''
        if pf < 0.001:
            return '<0.001'
        return f'{pf:.3f}'
    except (ValueError, TypeError):
        return str(p) if pd.notna(p) else ''

def build_logit_forest_table(res, specs, outcome='output'):
    tbl = res['table']
    dm = res['model'].model.data.frame
    n_total = len(dm)
    n_case_total = int(pd.to_numeric(dm[outcome]).sum())
    empty = dict(OR=np.nan, L_CI=np.nan, U_CI=np.nan, p_value='', N_used=np.nan, n_case=np.nan)
    rows = []
    for s in specs:
        if s['type'] == 'cont':
            key = f"{s['var']} (per {s['unit']})"
            if key not in tbl.index:
                continue
            r = tbl.loc[key]
            rows.append(dict(label=s['label'], is_header=False, bold=True, indent=0, OR=r['OR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=format_p(r['p_value']), N_used=n_total, n_case=n_case_total))
            continue
        rows.append(dict(label=s['label'], is_header=True, bold=True, indent=0, **empty))
        for lvl in s['levels']:
            sub = dm[dm[s['var']].astype(str) == str(lvl)]
            n_lvl = len(sub)
            c_lvl = int(pd.to_numeric(sub[outcome]).sum())
            lab = s.get('level_labels', {}).get(lvl, lvl)
            if lvl == s['ref']:
                rows.append(dict(label=f'{lab} (ref)', is_header=False, bold=False, indent=1, OR=1.0, L_CI=np.nan, U_CI=np.nan, p_value='', N_used=n_lvl, n_case=c_lvl))
            else:
                key = f"{s['var']}: {lvl} (ref={s['ref']})"
                if key not in tbl.index:
                    continue
                r = tbl.loc[key]
                rows.append(dict(label=lab, is_header=False, bold=False, indent=1, OR=r['OR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'], N_used=n_lvl, n_case=c_lvl))
    return pd.DataFrame(rows).set_index('label')

def plot_forest_hierarchical(
    tbl,
    risk='OR',
    xlog=False,
    save=None,
    number_header='Cases (%)',
    effect_label=None,
    indent_col='indent',
    show_label_n=True,
    label_n_col='N_used',
    p_header='adj. p-value',
    mgus_col=None,
):
    t = tbl.copy()
    n = len(t)
    is_hdr = t['is_header'].fillna(False).to_numpy() if 'is_header' in t else np.zeros(n, bool)
    is_bold = t['bold'].fillna(False).astype(bool).to_numpy() if 'bold' in t else np.zeros(n, bool)
    indent = t[indent_col].fillna(0).astype(int).to_numpy() if indent_col in t.columns else np.zeros(n, int)
    OR = pd.to_numeric(t[risk], errors='coerce').to_numpy()
    L = pd.to_numeric(t['L_CI'], errors='coerce').to_numpy()
    U = pd.to_numeric(t['U_CI'], errors='coerce').to_numpy()
    L = np.where(L <= 0, np.nan, L)
    U = np.where(U <= 0, np.nan, U)
    Nv = pd.to_numeric(t[label_n_col], errors='coerce').to_numpy() if label_n_col in t else np.full(n, np.nan)
    Mv = pd.to_numeric(t[mgus_col], errors='coerce').to_numpy() if mgus_col and mgus_col in t else np.full(n, np.nan)
    y = np.arange(n)[::-1]
    fig, (axp, axt) = plt.subplots(
        1,
        2,
        figsize=(11.5, max(3.5, n * 0.62 + 1.2)),
        gridspec_kw={'width_ratios': [3, 2]},
        sharey=True,
    )
    m = ~is_hdr & np.isfinite(OR)
    if m.any():
        axp.errorbar(
            OR[m],
            y[m],
            xerr=np.vstack([OR[m] - L[m], U[m] - OR[m]]),
            fmt='s',
            color='black',
            markersize=7,
            capsize=4,
            linestyle='None',
        )
    ref_m = ~is_hdr & np.isfinite(OR) & (~np.isfinite(L) | ~np.isfinite(U))
    if ref_m.any():
        axp.plot(OR[ref_m], y[ref_m], 's', color='black', markersize=7, linestyle='None')
    axp.set_yticks(y)
    ylabels = []
    for lbl, hdr, ind, nv, mv in zip(t.index, is_hdr, indent, Nv, Mv):
        pad = '   ' * int(ind)
        txt = pad + str(lbl).strip()
        if show_label_n and (not hdr) and np.isfinite(nv):
            if np.isfinite(mv):
                txt += f'\n{pad}(N={int(nv):,}; MGUS={int(mv):,})'
            else:
                txt += f'\n{pad}(N={int(nv):,})'
        ylabels.append(txt)
    axp.set_yticklabels(ylabels, fontsize=11)
    for tick, hdr, bd in zip(axp.get_yticklabels(), is_hdr, is_bold):
        tick.set_ha('left')
        if hdr or bd:
            tick.set_fontweight('bold')
    axp.tick_params(axis='y', pad=200, length=0)
    for s in ['left', 'top', 'right']:
        axp.spines[s].set_visible(False)
    fin_L, fin_U = (L[np.isfinite(L)], U[np.isfinite(U)])
    if len(fin_L) and len(fin_U):
        xmin, xmax = (np.min(fin_L), np.max(fin_U))
        if xlog:
            axp.set_xscale('log')
            xmin = 0.1 if xmin <= 0 else xmin
            axp.set_xlim(xmin / 1.5, xmax * 1.5)
        else:
            span = xmax - xmin
            left = 1.0 - span * 0.5 if xmin >= 1.0 else xmin - 0.15 * span
            axp.set_xlim(max(left, -0.2), xmax + 0.15 * span)
    axp.axvline(1, ls='--', color='grey', lw=1)
    axp.set_xlabel(effect_label or {'OR': 'Odds ratio (95% CI)', 'HR': 'Hazard ratio (95% CI)'}.get(risk, risk))
    axp.set_ylim(-0.5, n - 0.5)
    axt.set_ylim(-0.5, n - 0.5)
    axt.axis('off')
    xpos = [0.0, 1.2, 2.7]
    hy = y.max() + 0.7
    axt.text(xpos[0], hy, number_header, weight='bold', ha='left', fontsize=12)
    axt.text(xpos[1], hy, f'{risk} (95% CI)', weight='bold', ha='left', fontsize=12)
    axt.text(xpos[2], hy, p_header, weight='bold', ha='right', fontsize=12)
    for yy, (idx, row), hdr in zip(y, t.iterrows(), is_hdr):
        if hdr:
            continue
        cval, nval = (row.get('n_case', np.nan), row.get('N_used', np.nan))
        if pd.notna(cval) and pd.notna(nval) and (nval > 0):
            num = f'{int(cval):,} ({cval / nval * 100:.0f}%)'
        elif pd.notna(cval):
            num = f'{int(cval):,}'
        else:
            num = ''
        if pd.notna(row.get(risk, np.nan)) and np.isfinite(row.get('L_CI', np.nan)) and np.isfinite(row.get('U_CI', np.nan)):
            ci = f"{row[risk]:.2f} ({row['L_CI']:.2f}–{row['U_CI']:.2f})"
        elif pd.notna(row.get(risk, np.nan)):
            ci = '1 (ref)'
        else:
            ci = ''
        axt.text(xpos[0], yy, num, va='center', ha='left', fontsize=11)
        axt.text(xpos[1], yy, ci, va='center', ha='left', fontsize=11)
        axt.text(xpos[2], yy, format_p(row.get('p_value', '')), va='center', ha='right', fontsize=11)
    plt.subplots_adjust(left=0.5, right=0.96, wspace=0.15)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

def make_cox_specs(covs, refs):
    specs = []
    for v in covs:
        base = dict(COX_VAR_SPECS.get(v, {'type': 'cont', 'label': v}))
        base['var'] = v
        if base['type'] == 'cat':
            base['ref'] = refs.get(v, base['levels'][0])
        specs.append(base)
    return specs

def build_cox_forest_table(res_tbl, df_model, specs, event_col):
    n_total = len(df_model)
    ev_total = int(df_model[event_col].sum())
    empty = dict(HR=np.nan, L_CI=np.nan, U_CI=np.nan, p_value='', N_used=np.nan, n_case=np.nan)
    rows = []
    for s in specs:
        v = s['var']
        if s['type'] == 'cont':
            if v not in res_tbl.index:
                continue
            r = res_tbl.loc[v]
            rows.append(dict(label=s['label'], is_header=False, bold=True, indent=0, HR=r['HR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'], N_used=n_total, n_case=ev_total))
            continue
        rows.append(dict(label=s['label'], is_header=True, bold=True, indent=0, **empty))
        for lvl in s['levels']:
            sub = df_model[df_model[v].astype(str) == str(lvl)]
            if len(sub) == 0:
                continue
            lab = s.get('level_labels', {}).get(lvl, lvl)
            n_lvl, e_lvl = (len(sub), int(sub[event_col].sum()))
            if lvl == s['ref']:
                rows.append(dict(label=f'{lab} (ref)', is_header=False, bold=False, indent=1, HR=1.0, L_CI=np.nan, U_CI=np.nan, p_value='', N_used=n_lvl, n_case=e_lvl))
            else:
                key = f"{v}_{str(lvl).replace(' ', '_')}"
                if key not in res_tbl.index:
                    continue
                r = res_tbl.loc[key]
                rows.append(dict(label=lab, is_header=False, bold=False, indent=1, HR=r['HR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'], N_used=n_lvl, n_case=e_lvl))
    return pd.DataFrame(rows).set_index('label')

def _format_p(p):
    try:
        pf = float(p)
        if np.isnan(pf):
            return ''
        return '<0.001' if pf < 0.001 else f'{pf:.3f}'
    except (ValueError, TypeError):
        return str(p) if pd.notna(p) else ''

def plot_forest_strata(
    rows,
    strata,
    data,
    strata_titles=None,
    xlog=True,
    xlim=None,
    xticks=None,
    effect_label='Odds ratio (95% CI)',
    n_header='N (cases; %)',
    ci_header='OR (95% CI)',
    p_header='P value',
    indent_step=0.07,
    row_h=0.62,
    label_w=3.1,
    footnote=None,
    save=None,
):
    strata_titles = strata_titles or {s: s for s in strata}
    nrow = len(rows)
    y = np.arange(nrow)[::-1].astype(float)
    widths = [label_w]
    for i, _ in enumerate(strata):
        if i > 0:
            widths.append(0.55)
        widths += [1.45, 2.1, 1.6, 0.7]
    fig_w = sum(widths) + 0.4
    fig_h = max(2.6, nrow * row_h + 1.9)
    fig, axes = plt.subplots(
        1,
        len(widths),
        figsize=(fig_w, fig_h),
        sharey=True,
        gridspec_kw={'width_ratios': widths, 'wspace': 0.04},
    )
    all_lo = [v['lo'] for s in strata for v in data.get(s, {}).values() if np.isfinite(v.get('lo', np.nan))]
    all_hi = [v['hi'] for s in strata for v in data.get(s, {}).values() if np.isfinite(v.get('hi', np.nan))]
    if xlim is None:
        lo, hi = (min(all_lo + [1.0]), max(all_hi + [1.0]))
        xlim = (lo / 1.35, hi * 1.35) if xlog else (lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    if xticks is None and xlog:
        cand = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
        xticks = [t for t in cand if xlim[0] <= t <= xlim[1]]
    y_top = nrow - 0.35
    for ax in axes:
        ax.set_ylim(-0.7, nrow + 0.25)
        ax.tick_params(left=False, labelleft=False)
        for s in ['left', 'right', 'top']:
            ax.spines[s].set_visible(False)
    axl = axes[0]
    axl.axis('off')
    tr = blended_transform_factory(axl.transAxes, axl.transData)
    for yy, r in zip(y, rows):
        axl.text(
            0.0 + indent_step * r.get('indent', 0),
            yy,
            r['label'],
            transform=tr,
            ha='left',
            va='center',
            fontsize=11,
            fontweight='bold' if r.get('bold') or r.get('header') else 'normal',
        )
    col = 1
    panel_bounds = []
    for si, s in enumerate(strata):
        if si > 0:
            axes[col].axis('off')
            col += 1
        ax_n, ax_f, ax_ci, ax_p = axes[col:col + 4]
        col += 4
        for a in (ax_n, ax_ci, ax_p):
            a.axis('off')
            a.set_xlim(0, 1)
        ax_n.text(0.95, y_top, n_header, ha='right', va='bottom', fontsize=10.5, fontweight='bold')
        ax_ci.text(0.05, y_top, ci_header, ha='left', va='bottom', fontsize=10.5, fontweight='bold')
        ax_p.text(0.95, y_top, p_header, ha='right', va='bottom', fontsize=10.5, fontweight='bold')
        if xlog:
            ax_f.set_xscale('log')
        ax_f.set_xlim(*xlim)
        ax_f.axvline(1, color='grey', lw=0.9, ls='--', zorder=0)
        ax_f.spines['bottom'].set_linewidth(0.8)
        if xticks is not None:
            ax_f.xaxis.set_major_locator(FixedLocator(xticks))
            ax_f.xaxis.set_minor_locator(NullLocator())
            ax_f.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax_f.tick_params(axis='x', labelsize=9.5)
        ax_f.set_xlabel(effect_label, fontsize=10)
        for yy, r in zip(y, rows):
            if r.get('header'):
                continue
            v = data.get(s, {}).get(r['key'])
            if not v:
                ax_ci.text(0.05, yy, 'NA', ha='left', va='center', fontsize=10.5, color='grey')
                continue
            n, N = (v.get('n'), v.get('N'))
            has_n = n is not None and np.isfinite(n)
            has_N = N is not None and np.isfinite(N) and (N > 0)
            if has_N and has_n:
                ntxt = f'{int(N):,} ({int(n):,}; {n / N * 100:.0f}%)'
            elif has_N:
                ntxt = f'{int(N):,}'
            elif has_n:
                ntxt = f'({int(n):,})'
            else:
                ntxt = ''
            ax_n.text(0.95, yy, ntxt, ha='right', va='center', fontsize=10.5)
            if v.get('ref'):
                ax_f.plot(1, yy, marker='s', color='black', ms=6.5, zorder=3)
                ax_ci.text(0.05, yy, '1 (ref)', ha='left', va='center', fontsize=10.5)
                continue
            est, lo, hi = (v.get('est', np.nan), v.get('lo', np.nan), v.get('hi', np.nan))
            if not np.isfinite(est):
                ax_ci.text(0.05, yy, 'NA', ha='left', va='center', fontsize=10.5, color='grey')
                continue
            ax_f.plot([lo, hi], [yy, yy], color='black', lw=1.3, solid_capstyle='butt', zorder=2)
            ax_f.plot(est, yy, marker='s', color='black', ms=6.5, zorder=3)
            ax_ci.text(0.05, yy, f'{est:.2f} ({lo:.2f}–{hi:.2f})', ha='left', va='center', fontsize=10.5)
            ax_p.text(0.95, yy, _format_p(v.get('p', '')), ha='right', va='center', fontsize=10.5)
        panel_bounds.append((s, ax_n, ax_p))
    plt.subplots_adjust(left=0.02, right=0.99, top=1 - 0.95 / fig_h, bottom=0.75 / fig_h)
    for s, ax_n, ax_p in panel_bounds:
        x0, x1 = (ax_n.get_position().x0, ax_p.get_position().x1)
        ytitle = ax_n.transData.transform((0, nrow + 0.1))
        ytitle = fig.transFigure.inverted().transform(ytitle)[1]
        fig.text(
            (x0 + x1) / 2,
            ytitle + 0.03,
            strata_titles[s],
            ha='center',
            va='bottom',
            fontsize=12,
            fontweight='bold',
        )
    if footnote:
        fig.text(0.02, 0.01, footnote, ha='left', va='bottom', fontsize=8.5, color='#444')
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    return fig

def draw_risk_table_manual(risk_df, ax_table, color_map=None, fontsize=None):
    color_map = color_map or {}
    ax_table.set_frame_on(False)
    ax_table.grid(False)
    ax_table.set_xticks([])
    ax_table.tick_params(axis='y', length=0)
    n_groups = len(risk_df.columns)
    y_pos_list = np.arange(n_groups)
    ax_table.set_yticks(y_pos_list)
    ax_table.set_yticklabels([])
    for j, group_name in enumerate(risk_df.columns[::-1]):
        y_pos = j
        color = color_map.get(group_name, 'black')
        for time_point, n_at_risk in risk_df[group_name].dropna().items():
            ax_table.text(
                time_point,
                y_pos,
                f'{int(n_at_risk):,}',
                ha='center',
                va='center',
                fontsize=fontsize,
                fontweight='bold',
                color=color,
                path_effects=[pe.withStroke(linewidth=0.8, foreground='white')],
            )
    ax_table.set_ylim(-1, n_groups - 0.5)

def plot_kaplan_meier(
    df,
    duration_col,
    event_col,
    group_col,
    x_label=None,
    y_label=None,
    group_order=None,
    palette=None,
    overall_pval=False,
    time_points=None,
    y_lim=None,
    save=None,
):
    if group_order is None:
        group_order = sorted(df[group_col].dropna().unique().tolist())
    palette = palette or {}
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(10, 8),
        sharex=True,
        gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.25},
    )
    ax_plot, ax_table = axes
    kmf = KaplanMeierFitter()
    risk_table_data = []
    for group_name in group_order:
        group_df = df[df[group_col] == group_name]
        if group_df.empty:
            continue
        T_g = group_df[duration_col]
        E_g = group_df[event_col]
        color = palette.get(group_name)
        label = f'{group_name} (n={len(group_df):,})'
        kmf.fit(T_g, event_observed=E_g, label=label)
        line_thickness = 3
        kmf.plot_survival_function(ax=ax_plot, ci_show=True, color=color, linewidth=line_thickness)
        line_artist = ax_plot.get_lines()[-1]
        line_artist.set_path_effects([pe.Stroke(linewidth=line_thickness + 1, foreground='black'), pe.Normal()])
        risk_counts = kmf.event_table['at_risk'].rename(group_name)
        risk_table_data.append(risk_counts)
    if time_points is None:
        max_time = df[duration_col].max()
        time_points = np.arange(0, np.floor(max_time) + 0.1, 1.0)
    else:
        time_points = np.asarray(time_points, dtype=float)
    risk_table_df = pd.concat(risk_table_data, axis=1)
    risk_table_df = risk_table_df.sort_index()
    risk_table_df = risk_table_df.ffill()
    risk_table_year = risk_table_df.reindex(time_points, method='ffill')
    draw_risk_table_manual(risk_table_year, ax_table, palette, fontsize=12)
    groups_all = df[group_col]
    T_all = df[duration_col]
    E_all = df[event_col]
    logrank_results_overall = multivariate_logrank_test(T_all, groups_all, E_all)
    p_value_overall = logrank_results_overall.p_value
    p_value_overall = 'p < 0.001' if p_value_overall < 0.001 else f'p = {p_value_overall:.3f}'
    print('--- Overall P-value ---')
    print(p_value_overall)
    print('---------------------------------------')
    logrank_results_pairwise = pairwise_logrank_test(T_all, groups_all, E_all)
    print('--- Pairwise Log-Rank Test Results ---')
    print(logrank_results_pairwise.summary)
    print('---------------------------------------')
    ax_plot.set_ylabel(y_label, fontsize=20)
    ax_plot.tick_params(axis='x', which='both', labelbottom=True, labelsize=20)
    ax_table.tick_params(axis='x', which='both', labelbottom=False, length=0)
    ax_plot.tick_params(axis='y', labelsize=20)
    ax_plot.set_xticks(time_points)
    ax_plot.set_xlim(time_points.min(), time_points.max())
    ax_table.set_xticks(time_points)
    ax_table.set_xlim(time_points.min(), time_points.max())
    if y_lim:
        ax_plot.set_ylim(y_lim[0], y_lim[-1])
    ax_plot.set_xlabel('')
    if x_label:
        ax_plot.annotate(
            x_label,
            xy=(0.5, 0.06),
            xycoords='axes fraction',
            xytext=(0, -48),
            textcoords='offset points',
            ha='center',
            va='top',
            fontsize=20,
        )
    if y_lim:
        ax_plot.set_ylim(y_lim[0], y_lim[-1])
    if overall_pval:
        ax_plot.text(
            0.5,
            0.9,
            f'Overall Log-Rank {p_value_overall}',
            transform=ax_plot.transAxes,
            fontsize=17,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.5),
        )
    ax_plot.grid(False)
    ax_plot.legend(loc='lower left', fontsize=17)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

def run_cox_analysis_and_format(
    df,
    duration_col,
    event_col,
    covariates,
    cluster_col=None,
    robust=False,
    reference_group_dict=None,
    penalizer=None,
    model_QC=None,
):
    df_cph = df.copy()
    formula_parts = []
    if reference_group_dict:
        for col, ref_group in reference_group_dict.items():
            categories = [c for c in df_cph[col].dropna().unique() if c != ref_group]
            for cat in categories:
                safe_cat_name = str(cat).replace(' ', '_')
                dummy_col_name = f'{col}_{safe_cat_name}'
                df_cph[dummy_col_name] = (df_cph[col] == cat).astype(int)
                formula_parts.append(dummy_col_name)
    cont_vars = [c for c in covariates if c not in (reference_group_dict or {})]
    formula_parts.extend(cont_vars)
    if not formula_parts:
        print('Error: No covariates to test.')
        return pd.DataFrame()
    analysis_cols = [duration_col, event_col] + formula_parts
    if cluster_col is not None:
        analysis_cols.append(cluster_col)
    analysis_cols = list(dict.fromkeys(analysis_cols))
    df_clean = df_cph[analysis_cols].dropna().copy()
    if len(df_clean) == 0:
        print('Error: No rows left after dropna.')
        return pd.DataFrame()
    if model_QC:
        pen_list = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]
        out = []
        for pen in pen_list:
            cph_tmp = CoxPHFitter(penalizer=pen)
            fit_kwargs = {'df': df_clean, 'duration_col': duration_col, 'event_col': event_col}
            if cluster_col is not None:
                fit_kwargs['cluster_col'] = cluster_col
            if robust:
                fit_kwargs['robust'] = True
            cph_tmp.fit(**fit_kwargs)
            s = cph_tmp.summary.copy().reset_index()
            if 'index' in s.columns:
                s = s.rename(columns={'index': 'variable'})
            if 'covariate' in s.columns:
                s = s.rename(columns={'covariate': 'variable'})
            s['penalizer'] = pen
            out.append(s[['variable', 'penalizer', 'coef', 'exp(coef)', 'p']])
        sens_df = pd.concat(out)
        plt.figure(figsize=(7, 5))
        sns.lineplot(data=sens_df, x='penalizer', y='exp(coef)', hue='variable', marker='o')
        plt.axhline(1.0, linestyle='--', color='gray', alpha=0.5)
        plt.xscale('log')
        plt.xlabel('Penalizer (log scale)')
        plt.ylabel('Hazard Ratio (exp(coef))')
        plt.title('Cox Penalizer Sensitivity Analysis')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()
    E = int(df_clean[event_col].sum())
    N = len(df_clean)
    print('N=', N, 'Events=', E, 'Event rate=', E / N)
    cph = CoxPHFitter(penalizer=penalizer)
    fit_kwargs = {
        'df': df_clean,
        'duration_col': duration_col,
        'event_col': event_col,
        'formula': ' + '.join(formula_parts),
    }
    if cluster_col is not None:
        fit_kwargs['cluster_col'] = cluster_col
    if robust:
        fit_kwargs['robust'] = True
    cph.fit(**fit_kwargs)
    summary_df = cph.summary.copy()
    formatted_df = summary_df.rename(columns={'exp(coef)': 'HR', 'exp(coef) lower 95%': 'L_CI', 'exp(coef) upper 95%': 'U_CI', 'p': 'p_value'})
    formatted_df['p_value'] = formatted_df['p_value'].apply(lambda p: f'{p:.3e}')
    formatted_df['N_used'] = len(df_clean)
    formatted_df['N_used_ref'] = np.nan
    cat_dummy_cols = set()
    if reference_group_dict:
        for col, ref_group in reference_group_dict.items():
            for cat in [c for c in df_cph[col].dropna().unique() if c != ref_group]:
                cat_dummy_cols.add(f"{col}_{str(cat).replace(' ', '_')}")
    n_case_map = {}
    level_N_map = {}
    for term in formatted_df.index:
        if term in cat_dummy_cols and term in df_clean.columns:
            n_case_map[term] = int(df_clean.loc[df_clean[term] == 1, event_col].sum())
            level_N_map[term] = int((df_clean[term] == 1).sum())
        else:
            n_case_map[term] = int(df_clean[event_col].sum())
            level_N_map[term] = len(df_clean)
    formatted_df['n_case'] = [n_case_map.get(t, np.nan) for t in formatted_df.index]
    formatted_df['N_used'] = [level_N_map.get(t, len(df_clean)) for t in formatted_df.index]
    c_index = concordance_index(df_clean[duration_col], -cph.predict_partial_hazard(df_clean), df_clean[event_col])
    print(f'**1. C-statistic (Concordance Index): {c_index:.4f}**')
    print('-' * 50)
    if model_QC:
        print('## 2. Proportional Hazards Assumption Test (Schoenfeld Residuals)')
        ph_results = cph.check_assumptions(df_clean, p_value_threshold=0.05, show_plots=False)
        print('--- P-value Summary of Test Results (Schoenfeld Residuals Test Interpretation) ---')
        display(ph_results)
    return (formatted_df, cph)

def _aj_cif(T, status, event=1):
    T = np.asarray(T, float)
    status = np.asarray(status, int)
    times = np.sort(np.unique(T[status != 0]))
    S, cif = (1.0, 0.0)
    out_t, out_c = ([0.0], [0.0])
    for t in times:
        n = (T >= t).sum()
        if n == 0:
            continue
        d_ev = ((T == t) & (status == event)).sum()
        d_all = ((T == t) & (status != 0)).sum()
        cif += S * d_ev / n
        S *= 1 - d_all / n
        out_t.append(t)
        out_c.append(cif)
    return (np.array(out_t), np.array(out_c))

def _aj_ci_lifelines(T, status, event=1, alpha=0.05):
    try:
        from lifelines import AalenJohansenFitter
        ajf = AalenJohansenFitter(calculate_variance=True, seed=0, alpha=alpha)
        ajf.fit(T, status, event_of_interest=event)
        ci = ajf.confidence_interval_
        return (ci.index.to_numpy(float), ci.iloc[:, 0].to_numpy(float), ci.iloc[:, 1].to_numpy(float))
    except Exception:
        return None

def _step_at(times, vals, t):
    idx = np.searchsorted(times, t, side='right') - 1
    return vals[idx] if idx >= 0 else 0.0

def plot_cif_by_group_panels(
    df,
    duration_col,
    status_col,
    group_col,
    group_order,
    palette=None,
    event_of_interest=1,
    time_points=None,
    ylim=None,
    hr_text=None,
    ref_group=None,
    show_ref=False,
    landmarks=(5, 10),
    show_ci=True,
    panel_w=4.2,
    ylabel='Cumulative incidence of MM (%)',
    xlabel='Years from screening',
    save=None,
):
    palette = palette or {}
    time_points = np.asarray(time_points if time_points is not None else np.arange(0, 13, 2), float)
    k = len(group_order)
    curves = {}
    for g in group_order:
        sub = df[df[group_col] == g]
        T, S = (sub[duration_col].to_numpy(float), sub[status_col].to_numpy(int))
        t, c = _aj_cif(T, S, event_of_interest)
        ci = _aj_ci_lifelines(T, S, event_of_interest) if show_ci else None
        curves[g] = dict(T=T, S=S, t=t, c=c, ci=ci, n=len(sub), ev=int((S == event_of_interest).sum()))
    if ylim is None:
        top = max((np.nanmax(v['ci'][2]) if v['ci'] is not None else v['c'].max() for v in curves.values()))
        ylim = (0, top * 1.25)
    fig, axes = plt.subplots(
        2,
        k,
        figsize=(panel_w * k, 4.9),
        gridspec_kw={'height_ratios': [4, 0.75], 'hspace': 0.36, 'wspace': 0.22},
        sharex='col',
        squeeze=False,
    )
    for j, g in enumerate(group_order):
        ax, axr = (axes[0, j], axes[1, j])
        v = curves[g]
        col = palette.get(g, 'black')
        if show_ref and ref_group and (g != ref_group):
            r = curves[ref_group]
            ax.step(
                r['t'],
                r['c'] * 100,
                where='post',
                color='grey',
                lw=1.4,
                ls='--',
                zorder=1,
                label=f'{ref_group} (reference)',
            )
        if v['ci'] is not None:
            ct, lo, hi = v['ci']
            ax.fill_between(
                ct,
                np.clip(lo, 0, None) * 100,
                hi * 100,
                step='post',
                color=col,
                alpha=0.18,
                lw=0,
                zorder=2,
            )
        ax.step(v['t'], v['c'] * 100, where='post', color=col, lw=2.4, zorder=3)
        ax.set_title(f"{g}\n(n={v['n']:,}; {v['ev']} progressions)", fontsize=11.5, fontweight='bold')
        ax.set_ylim(ylim[0] * 100, ylim[1] * 100)
        pad = 0.04 * (time_points.max() - time_points.min())
        ax.set_xlim(time_points.min() - pad, time_points.max() + pad)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=10)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=11)
        else:
            ax.tick_params(labelleft=False)
        lines = []
        for L in landmarks:
            if L <= time_points.max():
                est = _step_at(v['t'], v['c'], L) * 100
                if v['ci'] is not None:
                    lo_ = _step_at(v['ci'][0], v['ci'][1], L) * 100
                    hi_ = _step_at(v['ci'][0], v['ci'][2], L) * 100
                    lines.append(f'{L}-yr: {est:.1f}% ({max(lo_, 0):.1f}–{hi_:.1f})')
                else:
                    lines.append(f'{L}-yr: {est:.1f}%')
        ax.text(0.03, 0.97, '\n'.join(lines), transform=ax.transAxes, ha='left', va='top', fontsize=9.5)
        if hr_text and g in hr_text:
            ax.text(
                0.03,
                0.7,
                hr_text[g],
                transform=ax.transAxes,
                ha='left',
                va='top',
                fontsize=9.5,
                bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#999', lw=0.7),
            )
        if show_ref and ref_group and (g != ref_group):
            ax.legend(loc='lower right', fontsize=8.5, frameon=False)
        at_risk = [int((v['T'] >= t).sum()) for t in time_points]
        axr.set_ylim(-0.6, 0.6)
        axr.axis('off')
        for t, nrk in zip(time_points, at_risk):
            axr.text(t, -0.1, f'{nrk:,}', ha='center', va='center', fontsize=8.5, color=col, fontweight='bold')
        axr.text(
            0.0,
            0.62,
            'No. at risk',
            transform=axr.transAxes,
            ha='left',
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )
        ax.set_xticks(time_points)
        ax.tick_params(axis='x', labelbottom=True)
        ax.set_xlabel(xlabel, fontsize=10.5)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

def cohen_d(data1, data2):
    n1, n2 = (len(data1), len(data2))
    if n1 < 2 or n2 < 2:
        return np.nan
    mean1, mean2 = (np.mean(data1), np.mean(data2))
    std1, std2 = (np.std(data1, ddof=1), np.std(data2, ddof=1))
    s_pooled = np.sqrt(((n1 - 1) * std1 ** 2 + (n2 - 1) * std2 ** 2) / (n1 + n2 - 2))
    if s_pooled == 0:
        return 0.0
    d = (mean1 - mean2) / s_pooled
    return abs(d)

def plot_violin_with_stats(
    df,
    x_col,
    y_col,
    order=None,
    y_label=None,
    palette=None,
    save=None,
    star_annot=False,
    show_cohen_d=False,
    only_sig=False,
):

    def _p_to_star(p):
        if pd.isna(p):
            return 'ns'
        return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    plot_data = df[[x_col, y_col]].dropna()
    plot_data = plot_data[plot_data[x_col].isin(order)]
    pairs = list(combinations(order, 2))
    if not pairs:
        print(f"'{x_col}' has < 2 groups")
        return
    stats_results, raw_p = ({}, [])
    for a, b in pairs:
        d1 = plot_data[plot_data[x_col] == a][y_col]
        d2 = plot_data[plot_data[x_col] == b][y_col]
        if len(d1) < 2 or len(d2) < 2:
            stats_results[a, b] = (np.nan, np.nan)
            raw_p.append(np.nan)
            continue
        _, p = mannwhitneyu(d1, d2, alternative='two-sided')
        stats_results[a, b] = (p, cohen_d(d1, d2))
        raw_p.append(p)
    raw_p = np.array(raw_p)
    mask = pd.notna(raw_p)
    p_adj = np.full_like(raw_p, np.nan)
    if mask.any():
        _, p_adj[mask], _, _ = multipletests(raw_p[mask], alpha=0.05, method='fdr_bh')
    labels_txt = {}
    for i, (a, b) in enumerate(pairs):
        _, d_val = stats_results[a, b]
        pa = p_adj[i]
        if star_annot:
            txt = _p_to_star(pa)
        else:
            txt = 'n.s.' if pd.isna(pa) else f'p_adj={pa:.2e}'
        if show_cohen_d and (not star_annot):
            txt += '\n' + ('d=n/a' if pd.isna(d_val) else f'd={d_val:.2f}')
        labels_txt[a, b] = (txt, pa)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.violinplot(
        data=plot_data,
        x=x_col,
        y=y_col,
        order=order,
        linewidth=3,
        inner=None,
        cut=2,
        palette=palette,
        ax=ax,
    )
    sns.boxplot(
        data=plot_data,
        x=x_col,
        y=y_col,
        order=order,
        width=0.1,
        boxprops={'edgecolor': 'black', 'linewidth': 3, 'facecolor': 'white'},
        whiskerprops={'linewidth': 3},
        medianprops={'linewidth': 3},
        showfliers=False,
        showcaps=False,
        ax=ax,
    )
    ax.set_xlabel('')
    ax.set_ylabel(y_label, fontsize=20)
    ax.spines[['top', 'right']].set_visible(False)
    counts = plot_data[x_col].value_counts()
    ax.set_xticklabels([f'{g}\n(N = {counts.get(g, 0):,})' for g in order], fontsize=20)
    ax.tick_params(axis='y', labelsize=20)
    xpos = {g: i for i, g in enumerate(order)}
    ymax = plot_data[y_col].max()
    yrange = ymax - plot_data[y_col].min()
    h = yrange * 0.04
    step = yrange * 0.16
    base = ymax + yrange * 0.1
    draw_pairs = sorted(pairs, key=lambda pr: abs(xpos[pr[1]] - xpos[pr[0]]))
    if only_sig:
        draw_pairs = [pr for pr in draw_pairs if not pd.isna(labels_txt[pr][1]) and labels_txt[pr][1] < 0.05]
    for k, (a, b) in enumerate(draw_pairs):
        ia, ib = (xpos[a], xpos[b])
        y = base + k * step
        ax.plot([ia, ia, ib, ib], [y, y + h, y + h, y], lw=1.5, c='black', clip_on=False)
        ax.text(
            (ia + ib) / 2,
            y + h,
            labels_txt[a, b][0],
            ha='center',
            va='bottom',
            fontsize=22 if star_annot else 16,
            clip_on=False,
        )
    ax.set_ylim(top=base + len(draw_pairs) * step + step)
    plt.tight_layout()
    if save is not None:
        plt.savefig(save, bbox_inches='tight')
    plt.show()
    plt.close('all')

def clean_r_term(term, rename_dict=None):
    if ':' in term:
        parts = term.split(':')
        return ' x '.join([clean_r_term(p) for p in parts])
    t = term
    t = t.replace('is_IgA', 'is_IgA_')
    t = t.replace('is_IgG', 'is_IgG_')
    t = t.replace('major_conc_per01', 'major_conc_per01_')
    t = t.replace('Sex', 'Sex_')
    t = t.replace('Sex', 'Sex_')
    t = t.replace('Race_binary', 'Race_binary_')
    t = t.replace('hema_fh', 'hema_fh_')
    t = t.replace('Risk_Group_v3_rename', 'Risk_Group_')
    t = t.replace('Black/African American', 'Black')
    t = t.replace('Non-Black with FH of BC', 'FH_Positive')
    return rename_dict.get(t, t)

def r_term_to_py_covariate(r_term, covs, ref_levels):
    for col in sorted(covs, key=len, reverse=True):
        if r_term.startswith(col):
            level = r_term[len(col):]
            if col in ref_levels and level:
                return f'{col}_{level}'
            return r_term
    return r_term

def run_firth_cox_interaction(
    df,
    time_col,
    event_col,
    formula_str,
    ref_levels=None,
    maxit=50,
    maxstep=0.5,
    maxhs=5,
):
    model_df = df.dropna().copy()
    with TemporaryDirectory(prefix='promise_cox_') as temp_dir:
        temp_data = str(Path(temp_dir) / 'data.csv')
        temp_res = str(Path(temp_dir) / 'result.csv')
        temp_script = str(Path(temp_dir) / 'model.R')
        model_df.to_csv(temp_data, index=False)
        r_lines = ['library(survival)', 'library(coxphf)', f"dat <- read.csv('{temp_data}')"]
        if ref_levels:
            for col, ref in ref_levels.items():
                if col in model_df.columns:
                    r_lines.append(f"dat${col} <- relevel(as.factor(dat${col}), ref='{ref}')")
        full_formula = f'Surv({time_col}, {event_col}) ~ {formula_str}'
        r_lines.append(f'fit <- coxphf(formula = {full_formula}, data = dat, maxit = {maxit}, maxstep = {maxstep}, maxhs = {maxhs})')
        r_lines.append(f"\n    est <- fit$coefficients\n    res_df <- data.frame(\n        Term = names(est),\n        Coef = est,\n        HR = exp(est),\n        L_CI = fit$ci.lower,\n        U_CI = fit$ci.upper,\n        p_value = fit$prob\n    )\n    write.csv(res_df, '{temp_res}', row.names=FALSE)\n    ")
        with open(temp_script, 'w', encoding='utf-8') as f:
            f.write('\n'.join(r_lines))
        try:
            r_path = os.path.join(sys.prefix, 'Scripts', 'Rscript.exe')
            if not os.path.exists(r_path):
                r_path = os.path.join(sys.prefix, 'bin', 'Rscript.exe')
            if not os.path.exists(r_path):
                r_path = os.path.join(sys.prefix, 'bin', 'Rscript')
            if not os.path.exists(r_path):
                r_path = 'Rscript'
            cmd = [r_path, temp_script]
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, shell=False)
            result_df = pd.read_csv(temp_res)
        except subprocess.CalledProcessError as e:
            print('Error running R script:')
            print(e.stderr)
            raise
        except FileNotFoundError:
            print('Rscript not found. Please check your R installation and environment variables.')
            raise
        return result_df


def build_pcrowd(pcrowd_df, treat_mode='censor', verbose=False):
    d = pcrowd_df.copy()
    d['pi_mm_diagnosis'] = d['pi_mm_diagnosis'].astype(str)
    d = d[d['pi_mm_diagnosis'] != '3.0'].copy()
    for column in ['MM_Progression_Days', 'Last_FU_Days', 'Mort_Days', 'First_Therapy_Days']:
        d[column] = pd.to_numeric(d[column], errors='coerce')
    d = d[~d['First_Therapy_Days'].le(0)].copy()
    last_fu = d['Last_FU_Days']
    death = d['Mort_Days']
    dead = d['Mortality'].eq('Yes') if 'Mortality' in d else pd.Series(False, index=d.index)
    prog = d['MM_Progressor'].eq('Yes')
    prog_days = d['MM_Progression_Days'].where(prog)
    tx = d['First_Therapy_Days']
    tx_before_prog = d['Therapy_Before_Progression'].astype(bool)
    d['tx_before_prog'] = tx_before_prog
    d['hidden_prog'] = tx_before_prog & d['Progression_Time_Known'].astype(bool)
    if treat_mode == 'exclude':
        keep = ~tx_before_prog
        d, prog, prog_days, tx = d[keep].copy(), prog[keep], prog_days[keep], tx[keep]
        last_fu, death, dead = last_fu[keep], death[keep], dead[keep]
        tx_before_prog = tx_before_prog[keep]
    if treat_mode in ('censor', 'exclude'):
        event = (prog & ~tx_before_prog).astype(int)
        end = np.select([tx_before_prog, event == 1, dead], [tx, prog_days, death], default=last_fu)
    elif treat_mode == 'composite':
        event = (prog | tx_before_prog).astype(int)
        end = np.select([tx_before_prog, prog, dead], [tx, prog_days, death], default=last_fu)
    elif treat_mode == 'ignore':
        event = prog.astype(int)
        end = np.select([prog, dead], [prog_days, death], default=last_fu)
    else:
        raise ValueError(treat_mode)
    d['event_MM'] = event.values
    d['duration_MM_years'] = np.floor(end) / 365.25
    d['status_cr'] = np.select([prog & ~tx_before_prog, tx_before_prog, dead], [1, 2, 3], default=0)
    d['event_OS'] = dead.astype(int).values
    d['duration_OS_years'] = np.floor(np.where(dead, death, last_fu)) / 365.25
    d['Age'] = pd.to_numeric(d['Age_at_Sample'], errors='coerce')
    d['Sex'] = d['sex_pangea'].map({'Male': 'M', 'Female': 'F'})
    d['Race_black'] = np.where(d['race_pangea'].isin(['Black', 'African American']), 'Black', 'non-Black')
    d['major_conc'] = pd.to_numeric(d['major_conc'], errors='coerce')
    d['FLCRatio'] = pd.to_numeric(d['FLCRatio'], errors='coerce') if 'FLCRatio' in d else np.nan
    d['cohort'] = 'Incidentally detected'
    d['Age_per10'] = d['Age'] / 10.0
    d['major_conc_per01'] = d['major_conc'] / 0.1
    d['pc_key'] = d.index
    columns = ['cohort', 'Age', 'Age_per10', 'Sex', 'Race_black', 'major_type', 'major_conc', 'major_conc_per01', 'FLCRatio', 'event_MM', 'duration_MM_years', 'event_OS', 'duration_OS_years', 'tx_before_prog', 'hidden_prog', 'status_cr', 'pc_key']
    return d[[column for column in columns if column in d]].copy()


def build_cox_dataset_outcome_from_screen(
    df,
    outcome_col,
    outcome_days_col=None,
    last_fu_days_col=None,
    mort_days_col=None,
    mortality_col=None,
    outcome_yes_value=None,
):
    d = df.copy()
    d['event_status'] = d[outcome_col].map({'Yes': 1, 'No': 0})
    d = d[d['event_status'].isin([1, 0])].copy()
    d[mort_days_col] = pd.to_numeric(d[mort_days_col], errors='coerce')
    d[last_fu_days_col] = pd.to_numeric(d[last_fu_days_col], errors='coerce')
    d['censor_days'] = d[last_fu_days_col]
    d.loc[d[mortality_col] == 'Yes', 'censor_days'] = d.loc[d[mortality_col] == 'Yes', mort_days_col]
    event_days = np.floor(pd.to_numeric(d[outcome_days_col], errors='coerce'))
    d['duration_days'] = np.where(d['event_status'] == 1, event_days, d['censor_days'])
    d['duration_years'] = d['duration_days'] / 365.0
    d = d.dropna(subset=['event_status', 'duration_years']).copy()
    return d[d['duration_years'] >= 0].copy()


def build_logit_dataset_prior_outcome_to_mgus(
    df,
    outcome_col,
    outcome_days_col=None,
    min_lag_years=0,
):
    d = df.copy()
    relative_days = pd.to_numeric(d[outcome_days_col], errors='coerce')
    lag_days = np.floor(-relative_days)
    d['outcome_prior'] = np.where(relative_days.notna() & (lag_days >= min_lag_years * 365), 1, 0)
    d['mgus_at_screen'] = np.where(d['Ghobrial_Lab_Diagnosis_v3'] == 'MGUS', 1, 0)
    return d
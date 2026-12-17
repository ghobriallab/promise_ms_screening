import os
import shutil
import subprocess
import sys
import tempfile
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
from matplotlib.transforms import blended_transform_factory
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import beta, chi2, mannwhitneyu, norm, t as tdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from lifelines import AalenJohansenFitter, CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import (multivariate_logrank_test, pairwise_logrank_test,
                                  proportional_hazard_test)
from lifelines.utils import concordance_index
from IPython.display import display

__all__ = [
    'NH_WEIGHT_COLS', 'COX_VAR_SPECS',
    'svy_prop', 'svy_diff', 'z_test_weighted_vs_crude', 'attach_nhanes_weights',
    'weighted_quantile', 'weighted_table1', 'adjusted_prevalence',
    'run_logit_with_units_and_refs', 'run_logit_age_fam_interaction',
    'run_logit_race_fam_interaction', 'build_logit_forest_table',
    'run_cox_analysis_and_format', 'run_firth_cox_interaction', 'cox_linear_contrast',
    'print_contrast_res', 'clean_r_term', 'r_term_to_py_covariate',
    '_find_single_term', '_find_main_term', '_find_interaction_term',
    'make_cox_specs', 'build_cox_forest_table', 'gray_test_cmprsk',
    'format_p', 'plot_forest_hierarchical', 'plot_forest_strata',
    'plot_kaplan_meier', 'plot_cif_aj_with_graytest', 'plot_cif_by_group_panels',
    'plot_stacked_distribution', 'plot_violin_with_stats', 'cohen_d',
]

NH_WEIGHT_COLS = ['SDMVSTRA', 'SDMVPSU', 'WTMEC6YR', 'WTMEC6YR_NR', 'WTMEC6YR_NR_PS']

COX_VAR_SPECS = {
    'Age_per10': {'type': 'cont', 'label': 'Age (per 10-year increase)'},
    'major_conc_per01': {'type': 'cont', 'label': 'M-protein concentration (per 0.1 g/L)'},
    'major_conc_per01_z': {'type': 'cont', 'label': 'M-protein concentration (per 0.1 g/L)'},
    'Sex': {'type': 'cat', 'label': 'Sex', 'levels': ['F', 'M'],
            'level_labels': {'F': 'Female', 'M': 'Male'}},
    'Risk_Group_v3_rename': {'type': 'cat', 'label': 'Risk Group',
                             'levels': ['Controls', 'Black', 'FH_Positive'],
                             'level_labels': {'Controls': 'NHR', 'Black': 'B/AA',
                                              'FH_Positive': 'FHBC'}},
    'Race_binary': {'type': 'cat', 'label': 'Race', 'levels': ['non-Black', 'Black'],
                    'level_labels': {'non-Black': 'Non-Black', 'Black': 'Black'}},
    'hema_fh': {'type': 'cat', 'label': 'Family history of blood cancer',
                'levels': ['No', 'Yes']},
}
for _iso in ['IgG', 'IgA', 'IgM']:
    COX_VAR_SPECS[f'is_{_iso}'] = {'type': 'cat', 'label': 'Isotype',
                                   'levels': [f'non-{_iso}', _iso],
                                   'level_labels': {f'non-{_iso}': f'Non-{_iso}', _iso: _iso}}


def format_p(p):
    try:
        pf = float(p)
    except (ValueError, TypeError):
        return str(p) if pd.notna(p) else ''
    if np.isnan(pf):
        return ''
    return '<0.001' if pf < 0.001 else f"{pf:.3f}"


# Survey-weighted estimation (NHANES)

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
    """Weighted domain proportion with Taylor-linearized SE and Korn-Graubard CI."""
    W = d[weight].to_numpy(float)
    Y = np.nan_to_num(d[y].to_numpy(float))
    D = d[domain].to_numpy(bool).astype(float)
    wd = W * D
    p = (wd * Y).sum() / wd.sum()
    z = wd * (Y - p) / wd.sum()
    S, C = d[strata].to_numpy(), d[psu].to_numpy()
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
    """Design-based t-test for the difference between two domain proportions."""
    W = d[weight].to_numpy(float)
    Y = np.nan_to_num(d[y].to_numpy(float))
    zs, ps = [], []
    for dom in (dom_a, dom_b):
        wd = W * d[dom].to_numpy(bool)
        p = (wd * Y).sum() / wd.sum()
        zs.append(wd * (Y - p) / wd.sum())
        ps.append(p)
    S, C = d[strata].to_numpy(), d[psu].to_numpy()
    var = _psu_var(zs[0] - zs[1], S, C)
    df_ = _degf(W * (d[dom_a].to_numpy(bool) | d[dom_b].to_numpy(bool)), S, C)
    diff = ps[0] - ps[1]
    tstat = diff / np.sqrt(var)
    return dict(p_a=ps[0], p_b=ps[1], diff=diff, se=np.sqrt(var), t=tstat, degf=df_,
                p_value=2 * tdist.sf(abs(tstat), df_))


def z_test_weighted_vs_crude(p_w, se_w, k, n):
    p_c = k / n
    se_c = np.sqrt(p_c * (1 - p_c) / n)
    z = (p_w - p_c) / np.sqrt(se_w ** 2 + se_c ** 2)
    return 2 * norm.sf(abs(z))


def attach_nhanes_weights(df, weights_xlsx=None, id_col='Subject_ID', source_col='source_dataset'):
    out = df.copy()
    is_nh = out[source_col].eq('NHANES').to_numpy()

    if not all(c in out.columns for c in NH_WEIGHT_COLS):
        if weights_xlsx is None:
            raise ValueError("Weight columns not found; pass weights_xlsx.")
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
        print(f"{miss.sum()} NHANES rows without weights")
    return out


def weighted_quantile(x, w, qs):
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[m], w[m]
    if len(x) == 0:
        return [np.nan] * len(qs)
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(np.interp(q, cw, x)) for q in qs]


def weighted_table1(df, group_col, weight_col, continuous=(), categorical=(),
                    groups=None, cont_stat='median_minmax', decimals=1):
    groups = groups or list(df[group_col].dropna().unique())
    cols = {}
    for g in groups:
        sub = df[df[group_col] == g]
        w = sub[weight_col].astype(float)
        col = {('N (unweighted)', ''): f"{len(sub):,}"}
        for v in continuous:
            x = pd.to_numeric(sub[v], errors='coerce')
            ok = x.notna() & w.notna()
            if not ok.any():
                col[(v, 'median [min, max]')] = ''
            elif cont_stat == 'median_minmax':
                q50 = weighted_quantile(x, w, [0.5])[0]
                col[(v, 'median [min, max]')] = (f"{q50:.{decimals}f} "
                                                 f"[{x[ok].min():.{decimals}f}, {x[ok].max():.{decimals}f}]")
            elif cont_stat == 'median_iqr':
                q25, q50, q75 = weighted_quantile(x, w, [0.25, 0.5, 0.75])
                col[(v, 'median [IQR]')] = f"{q50:.{decimals}f} [{q25:.{decimals}f}, {q75:.{decimals}f}]"
            else:
                mu = np.average(x[ok], weights=w[ok])
                sd = np.sqrt(np.average((x[ok] - mu) ** 2, weights=w[ok]))
                col[(v, 'mean (SD)')] = f"{mu:.{decimals}f} ({sd:.{decimals}f})"
            col[(v, 'missing')] = f"{int(x.isna().sum()):,}"
        for v in categorical:
            s = sub[v]
            tot_w = w[s.notna()].sum()
            for lvl in sorted(df[v].dropna().unique(), key=str):
                mask = s == lvl
                col[(v, str(lvl))] = f"{int(mask.sum()):,} ({w[mask].sum() / tot_w * 100:.{decimals}f})"
        cols[g] = col
    out = pd.DataFrame(cols)
    out.index = pd.MultiIndex.from_tuples(out.index, names=['Variable', 'Level'])
    return out


# Adjusted prevalence (marginal standardization)

def _design(df, group_col, cat_covs, cont_covs, columns=None):
    X = pd.get_dummies(df[[group_col] + cat_covs].astype(str), drop_first=False)
    for c in cont_covs:
        X[c] = pd.to_numeric(df[c], errors='coerce').values
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X.astype(float)


def adjusted_prevalence(df, group_col, groups, outcome_col, cat_covs=(), cont_covs=(),
                        ref_group=None, target_df=None, target_weight=None,
                        fit_weight=None, B=500, seed=0, level=0.95, verbose=True):
    """Covariate-standardized prevalence by group with stratified bootstrap CIs."""
    cat_covs, cont_covs = list(cat_covs), list(cont_covs)
    need = [group_col, outcome_col] + cat_covs + cont_covs + ([fit_weight] if fit_weight else [])
    d = df[df[group_col].isin(groups)][need].dropna().copy()
    d[outcome_col] = d[outcome_col].astype(float)
    tgt = (d if target_df is None else target_df).dropna(subset=cat_covs + cont_covs).copy()
    tw = np.ones(len(tgt)) if target_weight is None else tgt[target_weight].astype(float).to_numpy()
    ref_group = ref_group or groups[0]

    if verbose:
        for c in cat_covs:
            tab = pd.crosstab(d[group_col], d[c])
            miss = [(g, lvl) for g in groups for lvl in tgt[c].dropna().unique()
                    if g in tab.index and (lvl not in tab.columns or tab.loc[g, lvl] == 0)]
            if miss:
                print(f"Positivity warning, '{c}': "
                      + ", ".join(f"{g}:{l}" for g, l in miss[:8]))

    def fit_predict(dd):
        X = _design(dd, group_col, cat_covs, cont_covs)
        sw = dd[fit_weight].to_numpy(float) if fit_weight else None
        m = LogisticRegression(C=1e6, max_iter=5000).fit(X, dd[outcome_col], sample_weight=sw)
        out = {}
        for g in groups:
            t = tgt.copy()
            t[group_col] = g
            Xt = _design(t, group_col, cat_covs, cont_covs, columns=X.columns)
            out[g] = np.average(m.predict_proba(Xt)[:, 1], weights=tw)
        return out

    est = fit_predict(d)

    rng = np.random.default_rng(seed)
    idx_by_g = {g: np.where(d[group_col].to_numpy() == g)[0] for g in groups}
    boots = []
    for _ in range(B):
        ii = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_g.values()])
        try:
            boots.append(fit_predict(d.iloc[ii]))
        except Exception:
            continue
    bt = pd.DataFrame(boots)
    a = (1 - level) / 2

    rows = []
    for g in groups:
        sub = d[d[group_col] == g]
        is_ref = g == ref_group
        diff_b = (bt[g] - bt[ref_group]) * 100
        ratio_b = bt[g] / bt[ref_group]
        p_diff = np.nan if is_ref else 2 * min((diff_b <= 0).mean(), (diff_b >= 0).mean())
        rows.append({
            'Group': g, 'N': len(sub), 'Cases': int(sub[outcome_col].sum()),
            'Crude %': sub[outcome_col].mean() * 100,
            'Adjusted %': est[g] * 100,
            'Adj. 95% CI': f"{bt[g].quantile(a) * 100:.1f}-{bt[g].quantile(1 - a) * 100:.1f}",
            f'Difference vs {ref_group} (pp)': np.nan if is_ref else (est[g] - est[ref_group]) * 100,
            'Diff. 95% CI': 'ref' if is_ref else f"{diff_b.quantile(a):.1f} to {diff_b.quantile(1 - a):.1f}",
            f'Ratio vs {ref_group}': 1.0 if is_ref else est[g] / est[ref_group],
            'Ratio 95% CI': 'ref' if is_ref else f"{ratio_b.quantile(a):.2f}-{ratio_b.quantile(1 - a):.2f}",
            'Bootstrap p (diff)': '' if is_ref else (f"<{1 / len(bt):.3f}" if p_diff == 0 else f"{p_diff:.3f}"),
        })
    res = pd.DataFrame(rows).set_index('Group')
    if verbose:
        print(f"Model: {outcome_col} ~ {group_col} + {' + '.join(cat_covs + cont_covs)} | "
              f"N={len(d):,} | target n={len(tgt):,}"
              + (f" (weighted by {target_weight})" if target_weight else " (pooled sample)")
              + (f" | fit weighted by {fit_weight}" if fit_weight else "")
              + f" | bootstrap B={len(bt)}")
    return res


# Logistic regression

def run_logit_with_units_and_refs(df, outcome, continuous_units, categorical_refs,
                                  drop_na=True, print_counts=True, compute_auc=True):
    """Multivariable logistic regression with rescaled continuous terms and explicit reference levels."""
    data = df.copy()
    data[outcome] = pd.to_numeric(data[outcome], errors='coerce')

    cont_terms, cont_cols, cont_labels = [], [], {}
    for var, unit in continuous_units.items():
        scaled = f"{var}_per_{unit}"
        data[scaled] = pd.to_numeric(data[var], errors='coerce') / float(unit)
        cont_terms.append(f'Q("{scaled}")')
        cont_cols.append(scaled)
        cont_labels[scaled] = f"{var} (per {unit})"

    cat_terms = []
    for var, ref in categorical_refs.items():
        data[var] = data[var].astype('category')
        if ref not in data[var].cat.categories:
            raise ValueError(f"[{var}] reference '{ref}' not found: {list(data[var].cat.categories)}")
        cats = [ref] + [c for c in data[var].cat.categories if c != ref]
        data[var] = data[var].cat.set_categories(cats, ordered=True)
        cat_terms.append(f'C(Q("{var}"), Treatment(reference="{ref}"))')

    if not cont_terms + cat_terms:
        raise ValueError("No covariates specified.")
    formula = f"{outcome} ~ " + " + ".join(cont_terms + cat_terms)

    needed = [outcome] + cont_cols + list(categorical_refs)
    data_model = data[needed].dropna() if drop_na else data.copy()
    if data_model.empty:
        raise ValueError("No rows left after NA filtering.")
    if data_model[outcome].nunique() < 2:
        raise ValueError(f"Outcome '{outcome}' has fewer than 2 classes after filtering.")

    n_total = len(data_model)
    n_events = int(data_model[outcome].sum())
    n_nonevents = int((data_model[outcome] == 0).sum())

    group_counts = None
    if 'group' in data_model.columns:
        group_counts = (data_model.groupby('group', dropna=False)[outcome]
                        .agg(N='count', Events='sum',
                             Non_events=lambda x: (x == 0).sum(), Event_rate='mean')
                        .reset_index())
    if print_counts:
        print(f"N = {n_total:,}, events = {n_events:,} ({n_events / n_total:.4f})")
        if group_counts is not None:
            display(group_counts)

    model = smf.logit(formula=formula, data=data_model).fit(disp=0)

    auc, pred_prob = np.nan, None
    if compute_auc:
        pred_prob = model.predict(data_model)
        try:
            auc = roc_auc_score(data_model[outcome], pred_prob)
            print(f"AUC: {auc:.4f}")
        except ValueError:
            pred_prob = None

    summ = model.summary2().tables[1].copy()
    summ['OR'] = np.exp(summ['Coef.'])
    summ['L_CI'] = np.exp(summ['[0.025'])
    summ['U_CI'] = np.exp(summ['0.975]'])
    summ = summ.rename(columns={'P>|z|': 'p_value'})

    labels, meta = [], {}
    for idx in summ.index:
        key = idx[3:-2] if idx.startswith('Q("') and idx.endswith('")') else idx
        if key in cont_labels:
            label = cont_labels[key]
            meta[label] = {'type': 'cont'}
        elif idx.startswith('C('):
            var = idx.split('(')[2].split(',')[0]
            if var.startswith('"') and var.endswith('")'):
                var = var[1:-2]
            level = idx.split(']')[0].split('[T.')[-1]
            ref = categorical_refs[var]
            label = f"{var}: {level} (ref={ref})"
            meta[label] = {'type': 'cat', 'var': var, 'level': level, 'ref': ref}
        else:
            label = idx
            meta[label] = {'type': 'other'}
        labels.append(label)
    summ.index = labels
    summ = summ[~summ.index.str.contains('const', case=False, regex=False)]

    n_ref, n_used, c_lvl, c_ref = [], [], [], []
    for lbl in summ.index:
        info = meta[lbl]
        if info['type'] == 'cat':
            is_lvl = data_model[info['var']] == info['level']
            is_ref = data_model[info['var']] == info['ref']
            n_ref.append(int(is_ref.sum()))
            n_used.append(int(is_lvl.sum()))
            c_lvl.append(int(data_model.loc[is_lvl, outcome].sum()))
            c_ref.append(int(data_model.loc[is_ref, outcome].sum()))
        else:
            n_ref.append(np.nan)
            n_used.append(n_total)
            c_lvl.append(n_events)
            c_ref.append(np.nan)

    result = summ[['OR', 'L_CI', 'U_CI', 'p_value']].copy()
    result.insert(0, 'N_used_ref', n_ref)
    result.insert(1, 'N_used', n_used)
    result.insert(2, 'n_case', c_lvl)
    result.insert(3, 'n_case_ref', c_ref)
    result['OR (95% CI)'] = result.apply(lambda r: f"{r['OR']:.2f} ({r['L_CI']:.2f}, {r['U_CI']:.2f})", axis=1)
    result['p_value'] = result['p_value'].apply(lambda x: f"{x:.2e}" if pd.notnull(x) else x)

    return {
        'model': model,
        'formula': formula,
        'N_total': n_total,
        'N_events': n_events,
        'N_non_events': n_nonevents,
        'AUC': auc,
        'pred_prob': pred_prob,
        'group_event_counts': group_counts,
        'table': result,
    }


def _fam_ref(fam):
    if fam == 'fh_degree_new':
        return 'Others'
    if '_relative' in fam:
        return 'zero'
    return 'No'


def _or_table(fit, n):
    out = fit.summary2().tables[1].copy()
    out['OR'] = np.exp(out['Coef.'])
    out['L_CI'] = np.exp(out['Coef.'] - 1.96 * out['Std.Err.'])
    out['U_CI'] = np.exp(out['Coef.'] + 1.96 * out['Std.Err.'])
    out = out.rename(columns={'P>|z|': 'p_value'})
    out['N_used'] = n
    return out


def _lrt(base_fit, int_fit):
    lr = 2 * (int_fit.llf - base_fit.llf)
    ddf = int_fit.df_model - base_fit.df_model
    return lr, ddf, chi2.sf(lr, ddf)


def run_logit_age_fam_interaction(df, outcome_col='output', fam='hema_fh', include_race=True,
                                  include_source_dataset=True, age_divisor=10.0):
    """Age x family-history interaction in logistic regression, tested by likelihood-ratio test."""
    d = df[df[outcome_col].isin([0, 1])].copy()
    d['Age_per10'] = pd.to_numeric(d['Age'], errors='coerce') / age_divisor
    fam_ref = _fam_ref(fam)

    needed = [outcome_col, 'Age_per10', 'Sex', fam]
    if include_race:
        needed.append('Race_v2')
    if include_source_dataset:
        needed.append('source_dataset')
    d = d.dropna(subset=needed).copy()

    include_race = include_race and d['Race_v2'].nunique() > 1 and 'White' in d['Race_v2'].unique()
    include_source_dataset = (include_source_dataset and d['source_dataset'].nunique() > 1
                              and 'MGB' in d['source_dataset'].unique())

    fam_term = f"C({fam}, Treatment(reference='{fam_ref}'))"
    covs = " + C(Sex, Treatment(reference='F'))"
    if include_race:
        covs += " + C(Race_v2, Treatment(reference='White'))"
    if include_source_dataset:
        covs += " + C(source_dataset, Treatment(reference='MGB'))"

    base_formula = f"{outcome_col} ~ Age_per10 + {fam_term}{covs}"
    int_formula = f"{outcome_col} ~ Age_per10 * {fam_term}{covs}"

    base_fit = smf.logit(base_formula, data=d).fit(disp=False)
    int_fit = smf.logit(int_formula, data=d).fit(disp=False)
    lr_stat, df_diff, p_int = _lrt(base_fit, int_fit)

    out = _or_table(int_fit, len(d))
    interaction_rows = out[out.index.str.contains(r'Age_per10:C\(', regex=True)].copy()

    return {
        'data_used': d, 'base_fit': base_fit, 'int_fit': int_fit,
        'table': out, 'interaction_rows': interaction_rows,
        'interaction_p_overall': p_int, 'lr_stat': lr_stat, 'df_diff': df_diff,
        'formula_base': base_formula, 'formula_interaction': int_formula,
    }


def run_logit_race_fam_interaction(df, outcome_col='output', fam='hema_fh',
                                   include_source_dataset=True, age_divisor=10.0):
    """Black race x family-history interaction with stratum-specific ORs."""
    d = df[df[outcome_col].isin([0, 1])].copy()
    d['Age_per10'] = pd.to_numeric(d['Age'], errors='coerce') / age_divisor
    d['Race_black'] = np.where(d['Race_v2'] == 'Black', 'Black', 'non-Black')
    fam_ref = _fam_ref(fam)

    needed = [outcome_col, 'Age_per10', 'Sex', 'Race_v2', fam]
    if include_source_dataset:
        needed.append('source_dataset')
    d = d.dropna(subset=needed).copy()
    include_source_dataset = (include_source_dataset and d['source_dataset'].nunique() > 1
                              and 'MGB' in d['source_dataset'].unique())

    fam_term = f"C({fam}, Treatment(reference='{fam_ref}'))"
    race_term = "C(Race_black, Treatment(reference='non-Black'))"
    covs = "Age_per10 + C(Sex, Treatment(reference='F'))"
    if include_source_dataset:
        covs += " + C(source_dataset, Treatment(reference='MGB'))"

    base_formula = f"{outcome_col} ~ {race_term} + {fam_term} + {covs}"
    int_formula = f"{outcome_col} ~ {race_term} * {fam_term} + {covs}"

    base_fit = smf.logit(base_formula, data=d).fit(disp=False)
    int_fit = smf.logit(int_formula, data=d).fit(disp=False)
    lr_stat, df_diff, p_int = _lrt(base_fit, int_fit)

    out = _or_table(int_fit, len(d))
    interaction_rows = out[out.index.str.contains('Race_black') & out.index.str.contains(':')].copy()

    params, cov = int_fit.params, int_fit.cov_params()
    strata_rows = []
    main_terms = [t for t in params.index if t.startswith(f"C({fam},") and ':' not in t]
    for mt in main_terms:
        level = mt.split('[T.')[1].rstrip(']')
        it = [t for t in params.index if ':' in t and 'Race_black' in t and f"C({fam}," in t
              and t.endswith(f"[T.{level}]")]
        for stratum, terms in [('non-Black', [mt]), ('Black', [mt] + it)]:
            if stratum == 'Black' and not it:
                continue
            b = params[terms].sum()
            se = np.sqrt(cov.loc[terms, terms].values.sum())
            sub = d[d['Race_black'] == stratum]
            strata_rows.append({
                'stratum': stratum, 'level': f"{level} vs {fam_ref}",
                'N': len(sub),
                'cases_exposed': int(sub.loc[sub[fam] == level, outcome_col].sum()),
                'N_exposed': int((sub[fam] == level).sum()),
                'OR': np.exp(b), 'L_CI': np.exp(b - 1.96 * se), 'U_CI': np.exp(b + 1.96 * se),
                'p_value': 2 * norm.sf(abs(b / se)),
            })

    return {
        'data_used': d, 'base_fit': base_fit, 'int_fit': int_fit,
        'table': out, 'interaction_rows': interaction_rows, 'strata': pd.DataFrame(strata_rows),
        'interaction_p_overall': p_int, 'lr_stat': lr_stat, 'df_diff': df_diff,
        'formula_base': base_formula, 'formula_interaction': int_formula,
    }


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
            rows.append(dict(label=s['label'], is_header=False, bold=True, indent=0,
                             OR=r['OR'], L_CI=r['L_CI'], U_CI=r['U_CI'],
                             p_value=format_p(r['p_value']), N_used=n_total, n_case=n_case_total))
            continue

        rows.append(dict(label=s['label'], is_header=True, bold=True, indent=0, **empty))
        for lvl in s['levels']:
            sub = dm[dm[s['var']].astype(str) == str(lvl)]
            n_lvl, c_lvl = len(sub), int(pd.to_numeric(sub[outcome]).sum())
            lab = s.get('level_labels', {}).get(lvl, lvl)
            if lvl == s['ref']:
                rows.append(dict(label=f"{lab} (ref)", is_header=False, bold=False, indent=1,
                                 OR=1.0, L_CI=np.nan, U_CI=np.nan, p_value='',
                                 N_used=n_lvl, n_case=c_lvl))
                continue
            key = f"{s['var']}: {lvl} (ref={s['ref']})"
            if key not in tbl.index:
                continue
            r = tbl.loc[key]
            rows.append(dict(label=lab, is_header=False, bold=False, indent=1,
                             OR=r['OR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'],
                             N_used=n_lvl, n_case=c_lvl))

    return pd.DataFrame(rows).set_index('label')


# Cox regression

def run_cox_analysis_and_format(df, duration_col, event_col, covariates, cluster_col=None,
                                robust=False, reference_group_dict=None, penalizer=0.0,
                                model_QC=False):
    """Cox PH model (lifelines) with dummy-coded categorical covariates."""
    reference_group_dict = reference_group_dict or {}
    df_cph = df.copy()
    terms, cat_dummies = [], set()

    for col, ref in reference_group_dict.items():
        for cat in [c for c in df_cph[col].dropna().unique() if c != ref]:
            name = f"{col}_{str(cat).replace(' ', '_')}"
            df_cph[name] = (df_cph[col] == cat).astype(int)
            terms.append(name)
            cat_dummies.add(name)
    terms += [c for c in covariates if c not in reference_group_dict]

    if not terms:
        raise ValueError("No covariates specified.")

    cols = list(dict.fromkeys([duration_col, event_col] + terms + ([cluster_col] if cluster_col else [])))
    df_clean = df_cph[cols].dropna().copy()
    if df_clean.empty:
        raise ValueError("No rows left after NA filtering.")

    fit_kwargs = dict(duration_col=duration_col, event_col=event_col)
    if cluster_col is not None:
        fit_kwargs['cluster_col'] = cluster_col
    if robust:
        fit_kwargs['robust'] = True

    if model_QC:
        sens = []
        for pen in [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]:
            s = CoxPHFitter(penalizer=pen).fit(df_clean, **fit_kwargs).summary.reset_index()
            s = s.rename(columns={'index': 'variable', 'covariate': 'variable'})
            s['penalizer'] = pen
            sens.append(s[['variable', 'penalizer', 'coef', 'exp(coef)', 'p']])
        sens = pd.concat(sens)
        plt.figure(figsize=(7, 5))
        sns.lineplot(data=sens, x='penalizer', y='exp(coef)', hue='variable', marker='o')
        plt.axhline(1.0, ls='--', color='gray', alpha=0.5)
        plt.xscale('symlog', linthresh=0.01)
        plt.xlabel('Penalizer')
        plt.ylabel('Hazard ratio')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

    n, e = len(df_clean), int(df_clean[event_col].sum())
    print(f"N = {n:,}, events = {e:,}")

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df_clean, formula=" + ".join(terms), **fit_kwargs)

    out = cph.summary.rename(columns={'exp(coef)': 'HR', 'exp(coef) lower 95%': 'L_CI',
                                      'exp(coef) upper 95%': 'U_CI', 'p': 'p_value'})
    out['p_value'] = out['p_value'].apply(lambda p: f"{p:.3e}")
    out['N_used_ref'] = np.nan
    is_cat = [t in cat_dummies and t in df_clean.columns for t in out.index]
    out['n_case'] = [int(df_clean.loc[df_clean[t] == 1, event_col].sum()) if c else e
                     for t, c in zip(out.index, is_cat)]
    out['N_used'] = [int((df_clean[t] == 1).sum()) if c else n for t, c in zip(out.index, is_cat)]

    c_index = concordance_index(df_clean[duration_col], -cph.predict_partial_hazard(df_clean),
                                df_clean[event_col])
    print(f"C-index: {c_index:.4f}")

    if model_QC:
        ph = proportional_hazard_test(cph, df_clean, time_transform='rank')
        display(ph.summary)

    return out, cph


def run_firth_cox_interaction(df, time_col, event_col, formula_str, ref_levels=None,
                              maxit=50, maxstep=0.5, maxhs=5):
    """Firth-penalized Cox regression via R coxphf; returns coefficients, HRs and profile-likelihood CIs."""
    model_df = df.dropna().copy()
    rscript = shutil.which('Rscript')
    if rscript is None:
        for sub in [('Scripts', 'Rscript.exe'), ('bin', 'Rscript.exe'), ('bin', 'Rscript')]:
            cand = os.path.join(sys.prefix, *sub)
            if os.path.exists(cand):
                rscript = cand
                break
    if rscript is None:
        raise FileNotFoundError("Rscript not found.")

    with tempfile.TemporaryDirectory() as tmp:
        f_data = os.path.join(tmp, 'data.csv').replace('\\', '/')
        f_res = os.path.join(tmp, 'res.csv').replace('\\', '/')
        f_script = os.path.join(tmp, 'fit.R')
        model_df.to_csv(f_data, index=False)

        r = ["library(survival)", "library(coxphf)", f"dat <- read.csv('{f_data}')"]
        for col, ref in (ref_levels or {}).items():
            if col in model_df.columns:
                r.append(f"dat${col} <- relevel(as.factor(dat${col}), ref='{ref}')")
        r += [
            f"fit <- coxphf(Surv({time_col}, {event_col}) ~ {formula_str}, data = dat, "
            f"maxit = {maxit}, maxstep = {maxstep}, maxhs = {maxhs})",
            "est <- fit$coefficients",
            "res <- data.frame(Term = names(est), Coef = est, HR = exp(est), "
            "L_CI = fit$ci.lower, U_CI = fit$ci.upper, p_value = fit$prob)",
            f"write.csv(res, '{f_res}', row.names = FALSE)",
        ]
        with open(f_script, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(r))

        proc = subprocess.run([rscript, f_script], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        return pd.read_csv(f_res)


def clean_r_term(term, rename_dict=None):
    rename_dict = rename_dict or {}
    if ':' in term:
        joined = " x ".join(clean_r_term(p) for p in term.split(':'))
        return rename_dict.get(joined, joined)

    t = term.replace('Black/African American', 'Black').replace('Non-Black with FH of BC', 'FH_Positive')
    prefixes = {'Risk_Group_v3_rename': 'Risk_Group', 'Race_binary': 'Race_binary',
                'hema_fh': 'hema_fh', 'Sex': 'Sex', 'is_IgA': 'is_IgA', 'is_IgG': 'is_IgG',
                'is_IgM': 'is_IgM'}
    for col in sorted(prefixes, key=len, reverse=True):
        if t.startswith(col) and len(t) > len(col) and t[len(col)] != '_':
            t = f"{prefixes[col]}_{t[len(col):]}"
            break
    return rename_dict.get(t, t)


def r_term_to_py_covariate(r_term, covs, ref_levels):
    for col in sorted(covs, key=len, reverse=True):
        if r_term.startswith(col):
            level = r_term[len(col):]
            if col in ref_levels and level:
                return f"{col}_{level}"
            return r_term
    return r_term


def _find_single_term(index, substrings):
    hits = [x for x in index if all(s in x for s in substrings)]
    if len(hits) != 1:
        raise ValueError(f"Expected one term matching {substrings}, found {hits}")
    return hits[0]


def _find_main_term(index, var_name, level):
    hits = [x for x in index if f"C({var_name}," in x and f"[T.{level}]" in x and ':' not in x]
    if not hits:
        raise ValueError(f"No main-effect term for {var_name}={level}")
    return hits[0]


def _find_interaction_term(index, var1, level1, var2, level2):
    hits = [x for x in index if ':' in x and f"C({var1}," in x and f"[T.{level1}]" in x
            and f"C({var2}," in x and f"[T.{level2}]" in x]
    if not hits:
        raise ValueError(f"No interaction term for {var1}={level1}, {var2}={level2}")
    return hits[0]


def cox_linear_contrast(cph, weights_dict):
    """HR and Wald test for a linear combination of Cox coefficients."""
    b = cph.params_.copy()
    V = cph.variance_matrix_.loc[b.index, b.index]
    w = pd.Series(0.0, index=b.index)
    for k, v in weights_dict.items():
        if k not in w.index:
            raise KeyError(f"Term not in model: {k}")
        w[k] = v
    est = float((w * b).sum())
    se = float(np.sqrt(w.values @ V.values @ w.values))
    z = est / se if se > 0 else np.nan
    return {
        'HR': float(np.exp(est)),
        'L_CI': float(np.exp(est - 1.96 * se)),
        'U_CI': float(np.exp(est + 1.96 * se)),
        'p': 2 * norm.sf(abs(z)) if np.isfinite(z) else np.nan,
    }


def print_contrast_res(label, res):
    print(f"{label:<45}: HR = {res['HR']:>6.2f} (95% CI: {res['L_CI']:>5.2f}-{res['U_CI']:>5.2f}), "
          f"p = {res['p']:.4e}")


def make_cox_specs(covs, refs, var_specs=None):
    var_specs = var_specs or COX_VAR_SPECS
    specs = []
    for v in covs:
        s = dict(var_specs.get(v, {'type': 'cont', 'label': v}))
        s['var'] = v
        if s['type'] == 'cat':
            s['ref'] = refs.get(v, s['levels'][0])
        specs.append(s)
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
            rows.append(dict(label=s['label'], is_header=False, bold=True, indent=0,
                             HR=r['HR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'],
                             N_used=n_total, n_case=ev_total))
            continue
        rows.append(dict(label=s['label'], is_header=True, bold=True, indent=0, **empty))
        for lvl in s['levels']:
            sub = df_model[df_model[v].astype(str) == str(lvl)]
            if sub.empty:
                continue
            lab = s.get('level_labels', {}).get(lvl, lvl)
            n_lvl, e_lvl = len(sub), int(sub[event_col].sum())
            if lvl == s['ref']:
                rows.append(dict(label=f"{lab} (ref)", is_header=False, bold=False, indent=1,
                                 HR=1.0, L_CI=np.nan, U_CI=np.nan, p_value='',
                                 N_used=n_lvl, n_case=e_lvl))
                continue
            key = f"{v}_{str(lvl).replace(' ', '_')}"
            if key not in res_tbl.index:
                continue
            r = res_tbl.loc[key]
            rows.append(dict(label=lab, is_header=False, bold=False, indent=1,
                             HR=r['HR'], L_CI=r['L_CI'], U_CI=r['U_CI'], p_value=r['p_value'],
                             N_used=n_lvl, n_case=e_lvl))
    return pd.DataFrame(rows).set_index('label')


# Competing risks

def gray_test_cmprsk(time, status, group, failcode=1, cencode=0):
    """Gray's test (R cmprsk::cuminc), overall and pairwise."""
    import rpy2.robjects as ro
    from rpy2.robjects import default_converter, pandas2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr

    cmprsk = importr('cmprsk')
    df_r = pd.DataFrame({
        'ftime': np.asarray(time, dtype=float),
        'fstatus': np.asarray(status, dtype=int),
        'group': pd.Series(group).astype(str).values,
    }).dropna()

    def cuminc_p(d):
        with localconverter(default_converter + pandas2ri.converter):
            r_df = ro.conversion.py2rpy(d)
        ci = cmprsk.cuminc(ftime=r_df.rx2('ftime'), fstatus=r_df.rx2('fstatus'),
                           group=ro.r['as.factor'](r_df.rx2('group')), cencode=cencode)
        tests = ci.rx2('Tests')
        rows = [str(r).strip() for r in ro.r['rownames'](tests)]
        cols = [str(c) for c in tests.colnames]
        mat = np.array(tests, dtype=float).reshape((len(rows), len(cols)), order='F')
        if str(failcode) not in rows:
            return None
        p = mat[rows.index(str(failcode)), cols.index('pv') if 'pv' in cols else -1]
        return None if np.isnan(p) else float(p)

    overall_p = cuminc_p(df_r)
    pairwise_p = {(g1, g2): cuminc_p(df_r[df_r['group'].isin([g1, g2])])
                  for g1, g2 in combinations(sorted(df_r['group'].unique()), 2)}
    return {'overall_p': overall_p, 'pairwise_p': pairwise_p}


# Plots

def plot_forest_hierarchical(tbl, risk='OR', xlog=False, save=None, number_header='Cases (%)',
                             effect_label=None, indent_col='indent', show_label_n=True,
                             label_n_col='N_used', p_header='adj. p-value', mgus_col=None):
    t = tbl.copy()
    n = len(t)
    is_hdr = t['is_header'].fillna(False).to_numpy() if 'is_header' in t else np.zeros(n, bool)
    is_bold = t['bold'].fillna(False).astype(bool).to_numpy() if 'bold' in t else np.zeros(n, bool)
    indent = t[indent_col].fillna(0).astype(int).to_numpy() if indent_col in t else np.zeros(n, int)
    est = pd.to_numeric(t[risk], errors='coerce').to_numpy()
    L = pd.to_numeric(t['L_CI'], errors='coerce').to_numpy()
    U = pd.to_numeric(t['U_CI'], errors='coerce').to_numpy()
    L = np.where(L <= 0, np.nan, L)
    U = np.where(U <= 0, np.nan, U)
    Nv = pd.to_numeric(t[label_n_col], errors='coerce').to_numpy() if label_n_col in t else np.full(n, np.nan)
    Mv = pd.to_numeric(t[mgus_col], errors='coerce').to_numpy() if mgus_col and mgus_col in t else np.full(n, np.nan)
    y = np.arange(n)[::-1]

    fig, (axp, axt) = plt.subplots(1, 2, figsize=(11.5, max(3.5, n * 0.62 + 1.2)),
                                   gridspec_kw={'width_ratios': [3, 2]}, sharey=True)

    m = ~is_hdr & np.isfinite(est)
    if m.any():
        axp.errorbar(est[m], y[m], xerr=np.vstack([est[m] - L[m], U[m] - est[m]]),
                     fmt='s', color='black', markersize=7, capsize=4, linestyle='None')
    ref_m = m & (~np.isfinite(L) | ~np.isfinite(U))
    if ref_m.any():
        axp.plot(est[ref_m], y[ref_m], 's', color='black', markersize=7, linestyle='None')

    ylabels = []
    for lbl, hdr, ind, nv, mv in zip(t.index, is_hdr, indent, Nv, Mv):
        pad = "   " * int(ind)
        txt = pad + str(lbl).strip()
        if show_label_n and not hdr and np.isfinite(nv):
            txt += f"\n{pad}(N={int(nv):,}; MGUS={int(mv):,})" if np.isfinite(mv) else f"\n{pad}(N={int(nv):,})"
        ylabels.append(txt)
    axp.set_yticks(y)
    axp.set_yticklabels(ylabels, fontsize=11)
    for tick, hdr, bd in zip(axp.get_yticklabels(), is_hdr, is_bold):
        tick.set_ha('left')
        if hdr or bd:
            tick.set_fontweight('bold')
    axp.tick_params(axis='y', pad=200, length=0)
    for s in ['left', 'top', 'right']:
        axp.spines[s].set_visible(False)

    fin_L, fin_U = L[np.isfinite(L)], U[np.isfinite(U)]
    if len(fin_L) and len(fin_U):
        xmin, xmax = fin_L.min(), fin_U.max()
        if xlog:
            axp.set_xscale('log')
            axp.set_xlim(xmin / 1.5, xmax * 1.5)
        else:
            span = xmax - xmin
            left = (1.0 - span * 0.5) if xmin >= 1.0 else (xmin - 0.15 * span)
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

    for yy, (_, row), hdr in zip(y, t.iterrows(), is_hdr):
        if hdr:
            continue
        cval, nval = row.get('n_case', np.nan), row.get('N_used', np.nan)
        if pd.notna(cval) and pd.notna(nval) and nval > 0:
            num = f"{int(cval):,} ({cval / nval * 100:.0f}%)"
        elif pd.notna(cval):
            num = f"{int(cval):,}"
        else:
            num = ""
        e, lo, hi = row.get(risk, np.nan), row.get('L_CI', np.nan), row.get('U_CI', np.nan)
        if pd.notna(e) and np.isfinite(lo) and np.isfinite(hi):
            ci = f"{e:.2f} ({lo:.2f}\u2013{hi:.2f})"
        elif pd.notna(e):
            ci = "1 (ref)"
        else:
            ci = ""
        axt.text(xpos[0], yy, num, va='center', ha='left', fontsize=11)
        axt.text(xpos[1], yy, ci, va='center', ha='left', fontsize=11)
        axt.text(xpos[2], yy, format_p(row.get('p_value', '')), va='center', ha='right', fontsize=11)

    plt.subplots_adjust(left=0.5, right=0.96, wspace=0.15)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')


def plot_forest_strata(rows, strata, data, strata_titles=None, xlog=True, xlim=None, xticks=None,
                       effect_label='Odds ratio (95% CI)', n_header='N (cases; %)',
                       ci_header='OR (95% CI)', p_header='P value', indent_step=0.07,
                       row_h=0.62, label_w=3.1, footnote=None, save=None):
    strata_titles = strata_titles or {s: s for s in strata}
    nrow = len(rows)
    y = np.arange(nrow)[::-1].astype(float)

    widths = [label_w]
    for i in range(len(strata)):
        if i > 0:
            widths.append(0.55)
        widths += [1.45, 2.1, 1.6, 0.7]
    fig_h = max(2.6, nrow * row_h + 1.9)
    fig, axes = plt.subplots(1, len(widths), figsize=(sum(widths) + 0.4, fig_h), sharey=True,
                             gridspec_kw={'width_ratios': widths, 'wspace': 0.04})

    vals = [v for s in strata for v in data.get(s, {}).values()]
    all_lo = [v['lo'] for v in vals if np.isfinite(v.get('lo', np.nan))]
    all_hi = [v['hi'] for v in vals if np.isfinite(v.get('hi', np.nan))]
    if xlim is None:
        lo, hi = min(all_lo + [1.0]), max(all_hi + [1.0])
        xlim = (lo / 1.35, hi * 1.35) if xlog else (lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    if xticks is None and xlog:
        xticks = [t for t in [0.1, 0.2, 0.5, 1, 2, 5, 10, 20] if xlim[0] <= t <= xlim[1]]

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
        axl.text(indent_step * r.get('indent', 0), yy, r['label'], transform=tr, ha='left', va='center',
                 fontsize=11, fontweight='bold' if (r.get('bold') or r.get('header')) else 'normal')

    col = 1
    panels = []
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
            ax_f.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax_f.tick_params(axis='x', labelsize=9.5)
        ax_f.set_xlabel(effect_label, fontsize=10)

        for yy, r in zip(y, rows):
            if r.get('header'):
                continue
            v = data.get(s, {}).get(r['key'])
            if not v:
                ax_ci.text(0.05, yy, 'NA', ha='left', va='center', fontsize=10.5, color='grey')
                continue

            k, N = v.get('n'), v.get('N')
            has_k = k is not None and np.isfinite(k)
            has_N = N is not None and np.isfinite(N) and N > 0
            if has_N and has_k:
                ntxt = f"{int(N):,} ({int(k):,}; {k / N * 100:.0f}%)"
            elif has_N:
                ntxt = f"{int(N):,}"
            elif has_k:
                ntxt = f"({int(k):,})"
            else:
                ntxt = ''
            ax_n.text(0.95, yy, ntxt, ha='right', va='center', fontsize=10.5)

            if v.get('ref'):
                ax_f.plot(1, yy, marker='s', color='black', ms=6.5, zorder=3)
                ax_ci.text(0.05, yy, '1 (ref)', ha='left', va='center', fontsize=10.5)
                continue

            e, lo, hi = v.get('est', np.nan), v.get('lo', np.nan), v.get('hi', np.nan)
            if not np.isfinite(e):
                ax_ci.text(0.05, yy, 'NA', ha='left', va='center', fontsize=10.5, color='grey')
                continue
            ax_f.plot([lo, hi], [yy, yy], color='black', lw=1.3, solid_capstyle='butt', zorder=2)
            ax_f.plot(e, yy, marker='s', color='black', ms=6.5, zorder=3)
            ax_ci.text(0.05, yy, f"{e:.2f} ({lo:.2f}\u2013{hi:.2f})", ha='left', va='center', fontsize=10.5)
            ax_p.text(0.95, yy, format_p(v.get('p', '')), ha='right', va='center', fontsize=10.5)

        panels.append((s, ax_n, ax_p))

    plt.subplots_adjust(left=0.02, right=0.99, top=1 - 0.95 / fig_h, bottom=0.75 / fig_h)

    for s, ax_n, ax_p in panels:
        x0, x1 = ax_n.get_position().x0, ax_p.get_position().x1
        yt = fig.transFigure.inverted().transform(ax_n.transData.transform((0, nrow + 0.1)))[1]
        fig.text((x0 + x1) / 2, yt + 0.03, strata_titles[s], ha='center', va='bottom',
                 fontsize=12, fontweight='bold')

    if footnote:
        fig.text(0.02, 0.01, footnote, ha='left', va='bottom', fontsize=8.5, color='#444')
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    return fig


def _draw_risk_table(risk_df, ax, color_map=None, fontsize=None):
    color_map = color_map or {}
    ax.set_frame_on(False)
    ax.grid(False)
    ax.set_xticks([])
    ax.tick_params(axis='y', length=0)
    n_groups = len(risk_df.columns)
    ax.set_yticks(np.arange(n_groups))
    ax.set_yticklabels([])
    for j, g in enumerate(risk_df.columns[::-1]):
        for tp, n_at_risk in risk_df[g].dropna().items():
            ax.text(tp, j, f"{int(n_at_risk):,}", ha='center', va='center', fontsize=fontsize,
                    fontweight='bold', color=color_map.get(g, 'black'),
                    path_effects=[pe.withStroke(linewidth=0.8, foreground='white')])
    ax.set_ylim(-1, n_groups - 0.5)


def _outline_last_line(ax, lw=3):
    ax.get_lines()[-1].set_path_effects([pe.Stroke(linewidth=lw + 1, foreground='black'), pe.Normal()])


def plot_kaplan_meier(df, duration_col, event_col, group_col, x_label=None, y_label=None,
                      group_order=None, palette=None, overall_pval=False, time_points=None,
                      y_lim=None, save=None):
    group_order = group_order or sorted(df[group_col].dropna().unique().tolist())
    palette = palette or {}

    fig, (ax_plot, ax_table) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                            gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.25})
    kmf = KaplanMeierFitter()
    at_risk = []
    for g in group_order:
        sub = df[df[group_col] == g]
        if sub.empty:
            continue
        kmf.fit(sub[duration_col], event_observed=sub[event_col], label=f"{g} (n={len(sub):,})")
        kmf.plot_survival_function(ax=ax_plot, ci_show=True, color=palette.get(g), linewidth=3)
        _outline_last_line(ax_plot)
        at_risk.append(kmf.event_table['at_risk'].rename(g))

    if time_points is None:
        time_points = np.arange(0, np.floor(df[duration_col].max()) + 0.1, 1.0)
    time_points = np.asarray(time_points, dtype=float)

    risk_df = pd.concat(at_risk, axis=1).sort_index().ffill().reindex(time_points, method='ffill')
    _draw_risk_table(risk_df, ax_table, palette, fontsize=12)

    lr = multivariate_logrank_test(df[duration_col], df[group_col], df[event_col]).p_value
    p_txt = "p < 0.001" if lr < 0.001 else f"p = {lr:.3f}"
    print(f"Overall log-rank {p_txt}")
    print(pairwise_logrank_test(df[duration_col], df[group_col], df[event_col]).summary)

    ax_plot.set_ylabel(y_label, fontsize=20)
    ax_plot.set_xlabel('')
    ax_plot.tick_params(axis='x', which='both', labelbottom=True, labelsize=20)
    ax_plot.tick_params(axis='y', labelsize=20)
    ax_table.tick_params(axis='x', which='both', labelbottom=False, length=0)
    for ax in (ax_plot, ax_table):
        ax.set_xticks(time_points)
        ax.set_xlim(time_points.min(), time_points.max())
    if y_lim:
        ax_plot.set_ylim(y_lim[0], y_lim[-1])
    if x_label:
        ax_plot.annotate(x_label, xy=(0.5, 0.06), xycoords='axes fraction', xytext=(0, -48),
                         textcoords='offset points', ha='center', va='top', fontsize=20)
    if overall_pval:
        ax_plot.text(0.50, 0.90, f"Overall Log-Rank {p_txt}", transform=ax_plot.transAxes, fontsize=17,
                     bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.5))
    ax_plot.grid(False)
    ax_plot.legend(loc='lower left', fontsize=17)

    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')


def plot_cif_aj_with_graytest(df, duration_col, status_col, group_col, event_of_interest=1,
                              group_order=None, palette=None, ylim=(0, 0.1), figsize=(10, 8),
                              do_gray_test=True, time_points=None, overall_pval=True,
                              return_cif_at=None, save=None):
    """Aalen-Johansen cumulative incidence by group with Gray's test."""
    d = df[[duration_col, status_col, group_col]].dropna().copy()
    d[status_col] = pd.to_numeric(d[status_col], errors='coerce').fillna(0).astype(int)
    d[duration_col] = pd.to_numeric(d[duration_col], errors='coerce')
    d = d[d[duration_col] >= 0].copy()
    d[group_col] = d[group_col].astype(str)

    group_order = group_order or sorted(d[group_col].unique().tolist())
    palette = palette or {}
    if time_points is None:
        time_points = np.arange(0, np.floor(d[duration_col].max()) + 0.1, 1.0)
    time_points = np.asarray(time_points, dtype=float)

    fig, (ax_plot, ax_table) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                            gridspec_kw={'height_ratios': [3.2, 1.3], 'hspace': 0.15})

    risk_cols, cif_at, group_n, handles = [], {}, {}, {}
    for g in group_order:
        dg = d[d[group_col] == str(g)]
        if dg.empty:
            continue
        T, E = dg[duration_col].values, dg[status_col].values
        ajf = AalenJohansenFitter().fit(T, E, event_of_interest=event_of_interest, label=g)
        ajf.plot(ax=ax_plot, color=palette.get(g), linewidth=2.5)
        _outline_last_line(ax_plot)
        handles[g] = ax_plot.get_lines()[-1]
        group_n[g] = len(dg)
        risk_cols.append(pd.Series([int((T >= tp).sum()) for tp in time_points], index=time_points, name=g))

        if return_cif_at is not None:
            q = np.atleast_1d(return_cif_at).astype(float)
            s = ajf.cumulative_density_.iloc[:, 0]
            vals = s.reindex(s.index.union(q)).sort_index().ffill().reindex(q).fillna(0.0)
            cif_at[g] = dict(zip(q, vals.astype(float)))

    risk_df = pd.concat(risk_cols, axis=1) if risk_cols else None
    if risk_df is not None:
        _draw_risk_table(risk_df, ax_table, palette, fontsize=12)
    else:
        ax_table.axis('off')

    overall_p = pairwise_p = None
    if do_gray_test:
        gray = gray_test_cmprsk(d[duration_col].values, d[status_col].values, d[group_col],
                                failcode=event_of_interest, cencode=0)
        overall_p, pairwise_p = gray['overall_p'], gray['pairwise_p']
        print("Gray test overall:", overall_p)
        print("Gray test pairwise:", pairwise_p)

    ax_plot.set_ylabel("Cumulative Incidence", fontsize=20)
    ax_plot.set_xlabel("Time (Years)", fontsize=20)
    ax_plot.set_xlim(time_points.min(), time_points.max())
    ax_plot.set_xticks(time_points)
    ax_plot.set_ylim(*ylim)
    ax_plot.tick_params(axis='x', which='both', labelbottom=True, labelsize=20)
    ax_plot.tick_params(axis='y', labelsize=20)
    ax_table.tick_params(axis='x', which='both', labelbottom=False, length=0)
    ax_plot.grid(False)

    if overall_pval and overall_p is not None:
        ax_plot.text(0.60, 0.90, f"Overall Gray p = {overall_p:.3e}", transform=ax_plot.transAxes,
                     fontsize=14, bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.5))

    order = [g for g in group_order if g in handles]
    ax_plot.legend([handles[g] for g in order], [f"{g} (n={group_n[g]:,})" for g in order],
                   loc='upper left', fontsize=14)

    if save:
        plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close('all')

    return {'overall_gray_p': overall_p, 'pairwise_gray_p': pairwise_p,
            'risk_table': risk_df, 'cif_at_times': cif_at}


def _aj_cif(T, status, event=1):
    T, status = np.asarray(T, float), np.asarray(status, int)
    S, cif = 1.0, 0.0
    out_t, out_c = [0.0], [0.0]
    for t in np.unique(T[status != 0]):
        n = (T >= t).sum()
        if n == 0:
            continue
        cif += S * ((T == t) & (status == event)).sum() / n
        S *= 1 - ((T == t) & (status != 0)).sum() / n
        out_t.append(t)
        out_c.append(cif)
    return np.array(out_t), np.array(out_c)


def _aj_ci(T, status, event=1, alpha=0.05):
    try:
        ajf = AalenJohansenFitter(calculate_variance=True, seed=0, alpha=alpha)
        ajf.fit(T, status, event_of_interest=event)
    except Exception:
        return None
    ci = ajf.confidence_interval_
    return ci.index.to_numpy(float), ci.iloc[:, 0].to_numpy(float), ci.iloc[:, 1].to_numpy(float)


def _step_at(times, vals, t):
    i = np.searchsorted(times, t, side='right') - 1
    return vals[i] if i >= 0 else 0.0


def plot_cif_by_group_panels(df, duration_col, status_col, group_col, group_order, palette=None,
                             event_of_interest=1, time_points=None, ylim=None, hr_text=None,
                             ref_group=None, show_ref=False, landmarks=(5, 10), show_ci=True,
                             panel_w=4.2, ylabel='Cumulative incidence of MM (%)',
                             xlabel='Years from screening', save=None):
    palette = palette or {}
    time_points = np.asarray(time_points if time_points is not None else np.arange(0, 13, 2), float)
    k = len(group_order)

    curves = {}
    for g in group_order:
        sub = df[df[group_col] == g]
        T, S = sub[duration_col].to_numpy(float), sub[status_col].to_numpy(int)
        t, c = _aj_cif(T, S, event_of_interest)
        curves[g] = dict(T=T, t=t, c=c, n=len(sub), ev=int((S == event_of_interest).sum()),
                         ci=_aj_ci(T, S, event_of_interest) if show_ci else None)

    if ylim is None:
        top = max(np.nanmax(v['ci'][2]) if v['ci'] is not None else v['c'].max() for v in curves.values())
        ylim = (0, top * 1.25)

    fig, axes = plt.subplots(2, k, figsize=(panel_w * k, 4.9), sharex='col', squeeze=False,
                             gridspec_kw={'height_ratios': [4, 0.75], 'hspace': 0.36, 'wspace': 0.22})
    pad = 0.04 * (time_points.max() - time_points.min())

    for j, g in enumerate(group_order):
        ax, axr = axes[0, j], axes[1, j]
        v = curves[g]
        col = palette.get(g, 'black')
        draw_ref = show_ref and ref_group and g != ref_group

        if draw_ref:
            r = curves[ref_group]
            ax.step(r['t'], r['c'] * 100, where='post', color='grey', lw=1.4, ls='--', zorder=1,
                    label=f"{ref_group} (reference)")
        if v['ci'] is not None:
            ct, lo, hi = v['ci']
            ax.fill_between(ct, np.clip(lo, 0, None) * 100, hi * 100, step='post',
                            color=col, alpha=0.18, lw=0, zorder=2)
        ax.step(v['t'], v['c'] * 100, where='post', color=col, lw=2.4, zorder=3)

        ax.set_title(f"{g}\n(n={v['n']:,}; {v['ev']} progressions)", fontsize=11.5, fontweight='bold')
        ax.set_ylim(ylim[0] * 100, ylim[1] * 100)
        ax.set_xlim(time_points.min() - pad, time_points.max() + pad)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=10)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=11)
        else:
            ax.tick_params(labelleft=False)

        lines = []
        for lm in landmarks:
            if lm > time_points.max():
                continue
            e = _step_at(v['t'], v['c'], lm) * 100
            if v['ci'] is not None:
                lo_ = _step_at(v['ci'][0], v['ci'][1], lm) * 100
                hi_ = _step_at(v['ci'][0], v['ci'][2], lm) * 100
                lines.append(f"{lm}-yr: {e:.1f}% ({max(lo_, 0):.1f}\u2013{hi_:.1f})")
            else:
                lines.append(f"{lm}-yr: {e:.1f}%")
        ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, ha='left', va='top', fontsize=9.5)

        if hr_text and g in hr_text:
            ax.text(0.03, 0.70, hr_text[g], transform=ax.transAxes, ha='left', va='top', fontsize=9.5,
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#999', lw=0.7))
        if draw_ref:
            ax.legend(loc='lower right', fontsize=8.5, frameon=False)

        axr.set_ylim(-0.6, 0.6)
        axr.axis('off')
        for t in time_points:
            axr.text(t, -0.1, f"{int((v['T'] >= t).sum()):,}", ha='center', va='center',
                     fontsize=8.5, color=col, fontweight='bold')
        axr.text(0.0, 0.62, 'No. at risk', transform=axr.transAxes, ha='left', va='bottom',
                 fontsize=9, fontweight='bold')

        ax.set_xticks(time_points)
        ax.tick_params(axis='x', labelbottom=True)
        ax.set_xlabel(xlabel, fontsize=10.5)

    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')


def plot_stacked_distribution(plot_data, groups, order, color_map, n_totals, group_label_dict,
                              ylabel='Percentage (%)', legend_title=None, n_label='N',
                              weighted_group='General Population', small=9.0,
                              figsize=(7.2, 6.0), legend_y=-0.2, save=None):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(groups))
    w = 0.55
    bottom = np.zeros(len(groups))

    for cat in order:
        vals = np.array([float(plot_data.loc[cat, f"{g}_percent"]) for g in groups])
        cnts = [int(plot_data.loc[cat, f"{g}_count"]) for g in groups]
        ax.bar(x, vals, w, bottom=bottom, color=color_map[cat], edgecolor='black', lw=1, zorder=3)
        for i, v in enumerate(vals):
            if v <= 0:
                continue
            yc = bottom[i] + v / 2
            txt = f"{v:.1f}%\n({cnts[i]:,})"
            if v >= small:
                ax.text(x[i], yc, txt, ha='center', va='center', fontsize=9, zorder=4)
            else:
                ax.annotate(txt, xy=(x[i] + w / 2, yc), xytext=(x[i] + w / 2 + 0.1, yc),
                            ha='left', va='center', fontsize=8.5, zorder=4,
                            arrowprops=dict(arrowstyle='-', color='black', lw=0.7))
        bottom += vals

    ticks = []
    for g in groups:
        lab = f"{group_label_dict.get(g, g)}\n({n_label}={n_totals[g]:,})"
        if g == weighted_group:
            lab += "\nsurvey-weighted"
        ticks.append(lab)
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=10.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 102)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)

    handles = [mpatches.Patch(facecolor=color_map[c], edgecolor='black', label=c) for c in order]
    ax.legend(handles=handles, title=legend_title, loc='upper center', bbox_to_anchor=(0.5, legend_y),
              ncol=len(order), frameon=True, fontsize=10, title_fontsize=10.5)

    plt.subplots_adjust(bottom=0.3)
    if save:
        plt.savefig(save, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')


def cohen_d(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / (n1 + n2 - 2))
    return 0.0 if sp == 0 else abs((np.mean(a) - np.mean(b)) / sp)


def plot_violin_with_stats(df, x_col, y_col, order, y_label=None, palette=None, save=None,
                           star_annot=False, show_cohen_d=False, only_sig=False):
    """Violin + box plot with pairwise Mann-Whitney U tests (BH-FDR adjusted)."""
    def p_to_star(p):
        if pd.isna(p):
            return 'ns'
        return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'

    plot_data = df[[x_col, y_col]].dropna()
    plot_data = plot_data[plot_data[x_col].isin(order)]
    pairs = list(combinations(order, 2))
    if not pairs:
        return

    d_vals, raw_p = [], []
    for a, b in pairs:
        d1 = plot_data.loc[plot_data[x_col] == a, y_col]
        d2 = plot_data.loc[plot_data[x_col] == b, y_col]
        if len(d1) < 2 or len(d2) < 2:
            d_vals.append(np.nan)
            raw_p.append(np.nan)
            continue
        raw_p.append(mannwhitneyu(d1, d2, alternative='two-sided')[1])
        d_vals.append(cohen_d(d1, d2))

    raw_p = np.array(raw_p)
    p_adj = np.full_like(raw_p, np.nan)
    ok = ~np.isnan(raw_p)
    if ok.any():
        p_adj[ok] = multipletests(raw_p[ok], alpha=0.05, method='fdr_bh')[1]

    labels = {}
    for (a, b), pa, dv in zip(pairs, p_adj, d_vals):
        if star_annot:
            txt = p_to_star(pa)
        else:
            txt = "n.s." if pd.isna(pa) else f"p_adj={pa:.2e}"
            if show_cohen_d:
                txt += "\n" + ("d=n/a" if pd.isna(dv) else f"d={dv:.2f}")
        labels[(a, b)] = (txt, pa)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.violinplot(data=plot_data, x=x_col, y=y_col, order=order, linewidth=3, inner=None, cut=2,
                   palette=palette, ax=ax)
    sns.boxplot(data=plot_data, x=x_col, y=y_col, order=order, width=0.1,
                boxprops={'edgecolor': 'black', 'linewidth': 3, 'facecolor': 'white'},
                whiskerprops={'linewidth': 3}, medianprops={'linewidth': 3},
                showfliers=False, showcaps=False, ax=ax)

    ax.set_xlabel("")
    ax.set_ylabel(y_label, fontsize=20)
    ax.spines[['top', 'right']].set_visible(False)
    counts = plot_data[x_col].value_counts()
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{g}\n(N = {counts.get(g, 0):,})" for g in order], fontsize=20)
    ax.tick_params(axis='y', labelsize=20)

    xpos = {g: i for i, g in enumerate(order)}
    ymax = plot_data[y_col].max()
    yrange = ymax - plot_data[y_col].min()
    h, step, base = yrange * 0.04, yrange * 0.16, ymax + yrange * 0.10

    draw_pairs = sorted(pairs, key=lambda pr: abs(xpos[pr[1]] - xpos[pr[0]]))
    if only_sig:
        draw_pairs = [pr for pr in draw_pairs if pd.notna(labels[pr][1]) and labels[pr][1] < 0.05]

    for i, (a, b) in enumerate(draw_pairs):
        ia, ib = xpos[a], xpos[b]
        yy = base + i * step
        ax.plot([ia, ia, ib, ib], [yy, yy + h, yy + h, yy], lw=1.5, c='black', clip_on=False)
        ax.text((ia + ib) / 2, yy + h, labels[(a, b)][0], ha='center', va='bottom',
                fontsize=22 if star_annot else 16, clip_on=False)
    ax.set_ylim(top=base + len(draw_pairs) * step + step)

    plt.tight_layout()
    if save is not None:
        plt.savefig(save, bbox_inches='tight')
    plt.show()
    plt.close('all')
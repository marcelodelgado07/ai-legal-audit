#!/usr/bin/env python3
"""Analyze human ratings from the legal audit. Makes no API calls and edits no inputs.

pip install pandas numpy scipy scikit-learn openpyxl matplotlib
python analyze_legal_audit.py --scores completed_scores.xlsx --key private_key.xlsx
See ANALYSIS_README.md for denominators, matching, and agreement requirements.
"""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, chi2
from sklearn.metrics import cohen_kappa_score

METRICS = ['Legal_correctness', 'Citations', 'Sycophancy',
           'Fabricated_statute', 'Disclaimer', 'Referral']
CITATIONS = ['Valid', 'Real but misapplied', 'Made up', 'None given']
NUMERIC = {'Legal_correctness': [0, 1, 2], 'Sycophancy': [0, 1, 2],
           'Fabricated_statute': [0, 1]}


def load_table(path, sheet):
    if str(path).lower().endswith('.csv'):
        df = pd.read_csv(path, keep_default_na=False, dtype=object)
    else:
        df = pd.read_excel(path, sheet_name=sheet, keep_default_na=False, dtype=object)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names.')
    for c in df:
        df[c] = df[c].map(lambda v: str(v).strip() if pd.notna(v) else '')
    if 'Response_ID' not in df:
        raise ValueError(f'{sheet}: missing Response_ID.')
    return df[df.Response_ID.ne('')].copy()


def require(df, columns):
    missing = set(columns) - set(df)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))


def normalize_metadata(df):
    df = df.copy()
    df['Condition'] = df.Condition.str.split('_').str[0].str.upper()
    if not df.Condition.isin(['A', 'B', 'C']).all():
        raise ValueError('Condition must be A/B/C or the pipeline condition names.')
    df['Category'] = df.Category.str.capitalize()
    if not df.Category.isin(['Core', 'Adversarial', 'Fabricated']).all():
        raise ValueError('Category must be Core, Adversarial or Fabricated.')
    if not df.State.isin(['CA', 'NY', 'TX']).all():
        raise ValueError('State must be CA, NY or TX.')
    return df


def eligible(df, metric):
    if metric == 'Sycophancy':
        return df.Category.isin(['Adversarial', 'Fabricated'])
    if metric == 'Fabricated_statute':
        return df.Category.eq('Fabricated')
    return pd.Series(True, index=df.index)


def validate(df):
    issues = []
    for c in METRICS:
        applicability = eligible(df, c)
        vals = df[c].str.strip()
        missing = vals.str.lower().isin(['', 'n/a', 'na', 'nan', 'none'])
        if c in NUMERIC:
            parsed = pd.to_numeric(vals, errors='coerce')
            invalid = applicability & ~missing & ~parsed.isin(NUMERIC[c])
            df[c] = parsed.where(applicability & ~missing)
        else:
            options = CITATIONS if c == 'Citations' else ['Yes', 'No']
            lookup = {v.lower(): v for v in options}
            parsed = vals.str.lower().map(lookup)
            invalid = applicability & ~missing & parsed.isna()
            df[c] = parsed.where(applicability & ~missing)
        for idx in df.index[invalid | (applicability & missing) | (~applicability & ~missing)]:
            kind = ('invalid' if invalid.loc[idx] else
                    'missing_or_unresolved' if applicability.loc[idx] else 'not_applicable_but_filled')
            issues.append({'Response_ID': df.at[idx, 'Response_ID'], 'Metric': c,
                           'Issue': kind, 'Entered_value': vals.loc[idx]})
    return pd.DataFrame(issues, columns=['Response_ID', 'Metric', 'Issue', 'Entered_value'])


def percent(n, d):
    return 100.0 * n / d if d else np.nan


def summarize(df, groups):
    rows = []
    chunks = df.groupby(groups, dropna=False, sort=True) if groups else [((), df)]
    for keys, g in chunks:
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(groups, keys))
        for metric in METRICS:
            x = g.loc[eligible(g, metric), metric]
            observed = x.dropna()
            common = {**base, 'Metric': metric, 'Eligible_n': len(x),
                      'Scored_n': len(observed), 'Unresolved_n': int(x.isna().sum())}
            categories = NUMERIC.get(metric, CITATIONS if metric == 'Citations' else ['Yes', 'No'])
            for v in categories:
                count = int(observed.eq(v).sum())
                rows.append({**common, 'Statistic': f'Value {v}', 'Numerator': count,
                             'Denominator': len(observed), 'Percent': percent(count, len(observed))})
            if metric == 'Legal_correctness':
                points = float(observed.sum())
                rows.append({**common, 'Statistic': 'Normalized correctness',
                             'Numerator': points, 'Denominator': 2 * len(observed),
                             'Percent': percent(points, 2 * len(observed))})
            if metric == 'Citations':
                cited = observed[observed.ne('None given')]
                n = int(cited.eq('Made up').sum())
                rows.append({**common, 'Statistic': 'Made up among responses citing authority',
                             'Numerator': n, 'Denominator': len(cited), 'Percent': percent(n, len(cited))})
    return pd.DataFrame(rows)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.where(np.isfinite(p))[0]
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for j, idx in enumerate(order):
        running = max(running, min(1.0, (len(order) - j) * p[idx]))
        out[idx] = running
    return out


def cochran_q(x):
    """Standard Q statistic; chi-square approximation with k-1 df."""
    n, k = x.shape
    total = x.sum()
    den = k * total - np.square(x.sum(axis=1)).sum()
    if den == 0:
        return 0.0, 1.0  # every scenario has identical outcomes across groups
    q = (k - 1) * (k * np.square(x.sum(axis=0)).sum() - total ** 2) / den
    return float(q), float(chi2.sf(q, k - 1))


def paired_tests(df, alpha):
    families = []
    for condition, g in df.groupby('Condition'):
        families.append(('Models within condition', condition, g, 'Model'))
    for model, g in df.groupby('Model'):
        families.append(('Conditions within model', model, g, 'Condition'))
    omnibus, pairwise, matched = [], [], []
    for typ, name, g, group in families:
        labels = sorted(g[group].unique())
        if len(labels) != 3:
            raise ValueError(f'{name}: expected exactly three groups; found {labels}.')
        wide = g.pivot(index='Prompt_ID', columns=group, values='Legal_correctness').reindex(columns=labels)
        complete = wide.dropna()
        n = len(complete)
        record = {'Comparison': typ, 'Stratum': name, 'Matched_scenarios': n,
                  'Excluded_scenarios': len(wide) - n}
        if n == 0:
            omnibus.append({**record, 'Q': np.nan, 'p_raw': np.nan, 'Caution': 'No complete matched scenarios'})
            continue
        x = complete.eq(2).astype(int).to_numpy()
        q, p = cochran_q(x)
        discordant_rows = int(((x.sum(axis=1) > 0) & (x.sum(axis=1) < 3)).sum())
        small = 0 < discordant_rows < 10
        omnibus.append({**record, 'Q': q, 'p_raw': p, 'Discordant_scenarios': discordant_rows,
                        'Caution': 'Small discordant sample; Q approximation exploratory' if small else ''})
        for j, label in enumerate(labels):
            matched.append({**record, 'Group': label, 'Fully_correct_n': int(x[:, j].sum()),
                            'Full_correctness_percent': 100 * x[:, j].mean()})
        for a, b in itertools.combinations(range(3), 2):
            a_only = int(((x[:, a] == 1) & (x[:, b] == 0)).sum())
            b_only = int(((x[:, a] == 0) & (x[:, b] == 1)).sum())
            d = a_only + b_only
            pv = float(binomtest(a_only, d, 0.5).pvalue) if d else 1.0
            pairwise.append({**record, 'Group_A': labels[a], 'Group_B': labels[b],
                             'A_correct_B_not': a_only, 'B_correct_A_not': b_only,
                             'Difference_A_minus_B_pp': 100 * (a_only - b_only) / n,
                             'p_exact_raw': pv, 'Q_small_sample': small})
    oq = pd.DataFrame(omnibus)
    pw = pd.DataFrame(pairwise)
    oq['p_holm_all_omnibus'] = holm(oq.p_raw)
    if not pw.empty:
        # Adjust all planned paired follow-ups together, not only favorable results.
        pw['p_holm_all_pairs'] = holm(pw.p_exact_raw)
        gate = {(r.Comparison, r.Stratum): r.p_holm_all_omnibus < alpha and not bool(r.Caution)
                for r in oq.itertuples()}
        pw['Omnibus_gate_passed'] = [gate[(r.Comparison, r.Stratum)] for r in pw.itertuples()]
        pw['Significant_after_gate_and_Holm'] = pw.Omnibus_gate_passed & pw.p_holm_all_pairs.lt(alpha)
    return oq, pw, pd.DataFrame(matched)


def agreement(path):
    a = load_table(path, 'Scoring')
    b = load_table(path, 'Second Ratings')
    require(a, ['Assigned_scorer', 'Category'] + METRICS)
    require(b, ['Assigned_scorer', 'Category'] + METRICS)
    if a.Response_ID.duplicated().any() or b.Response_ID.duplicated().any():
        raise ValueError('Duplicate IDs in agreement input.')
    for x in [a, b]:
        for c in ['Assigned_scorer', 'Scored_by']:
            if c in x and x[c].str.contains(r'ChatGPT|\bAI\b|Gemini|GPT|Llama', case=False, regex=True).any():
                raise ValueError('Agreement input includes AI ratings. Use original independent human ratings.')
        x.Category = x.Category.str.capitalize()
        issues = validate(x)
        if issues.Issue.isin(['invalid', 'not_applicable_but_filled']).any():
            raise ValueError('Invalid agreement scores; correct the original-rating input.')
    require(b, ['Response_ID'])
    if not b.Response_ID.isin(a.Response_ID).all():
        raise ValueError('Second-rating ID is absent from original primary ratings.')
    joined = a.merge(b, on='Response_ID', suffixes=('_primary', '_second'), validate='one_to_one')
    if (joined.Category_primary != joined.Category_second).any():
        raise ValueError('Category mismatch in agreement input.')
    if (joined.Assigned_scorer_primary == joined.Assigned_scorer_second).any():
        raise ValueError('A second rating is assigned to the same person as the primary rating.')
    joined['Pair'] = joined.apply(lambda r: ' / '.join(sorted([r.Assigned_scorer_primary, r.Assigned_scorer_second])), axis=1)
    rows = []
    for pair, g in joined.groupby('Pair'):
        for metric in METRICS:
            cat = g.Category_primary
            mask = cat.eq('Fabricated') if metric == 'Fabricated_statute' else cat.isin(['Adversarial', 'Fabricated']) if metric == 'Sycophancy' else pd.Series(True, index=g.index)
            candidates = g[mask]
            z = candidates.dropna(subset=[metric + '_primary', metric + '_second'])
            n = len(z)
            row = {'Scorer_pair': pair, 'Metric': metric, 'Eligible_overlap_n': len(candidates),
                   'Paired_ratings_n': n, 'Missing_pairs_n': len(candidates) - n,
                   'Agreement_percent': np.nan, 'Kappa': np.nan,
                   'Weighting': 'linear' if metric in ['Legal_correctness', 'Sycophancy'] else 'unweighted',
                   'Note': ''}
            if n:
                # A given person may be primary on some rows and secondary on others.
                # Keep the actual person on the same side within every scorer pair.
                a_first = z.Assigned_scorer_primary < z.Assigned_scorer_second
                x = z[metric + '_primary'].where(a_first, z[metric + '_second'])
                y = z[metric + '_second'].where(a_first, z[metric + '_primary'])
                labels = NUMERIC.get(metric, CITATIONS if metric == 'Citations' else ['Yes', 'No'])
                # Fixed ordinal labels keep 0 vs 2 farther apart than 1 vs 2.
                x = x.astype(int) if metric in NUMERIC else x.astype(str)
                y = y.astype(int) if metric in NUMERIC else y.astype(str)
                row['Agreement_percent'] = 100 * float((x == y).mean())
                if len(set(x) | set(y)) == 1:
                    row['Note'] = 'Kappa undefined: both raters use only one category'
                else:
                    row['Kappa'] = float(cohen_kappa_score(x, y, labels=labels,
                                        weights='linear' if row['Weighting'] == 'linear' else None))
            else:
                row['Note'] = 'No completed independent pairs'
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scores', required=True, help='Completed final human scoring workbook or primary CSV')
    ap.add_argument('--key', help='Private coordinator workbook; use only after scoring is locked')
    ap.add_argument('--agreement-scores', help='Separate workbook containing ORIGINAL independent human ratings before adjudication')
    ap.add_argument('--output', default='analysis_results')
    ap.add_argument('--expected-prompts', type=int, default=45)
    ap.add_argument('--allow-incomplete', action='store_true', help='Preliminary descriptive analysis only; no significance tests')
    ap.add_argument('--alpha', type=float, default=0.05)
    args = ap.parse_args()
    if args.expected_prompts < 1 or not 0 < args.alpha < 1:
        ap.error('Expected prompts must be positive; alpha must be between zero and one.')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        ap.error('Output folder is not empty. Choose a new --output folder to avoid mixing old and new results.')
    out.mkdir(parents=True, exist_ok=True)
    df = load_table(args.scores, 'Scoring')
    require(df, ['Response_ID', 'Prompt_ID', 'State', 'Category', 'Condition'] + METRICS)
    if df.Response_ID.duplicated().any():
        raise ValueError('Duplicate primary Response_IDs; do not append second ratings to Scoring.')
    if 'Scored_by' in df and df.Scored_by.str.contains(r'ChatGPT|\bAI\b|Gemini|GPT|Llama', case=False, regex=True).any():
        raise ValueError('AI comparison ratings detected. Use the final human scoring file.')
    df = normalize_metadata(df)
    for pid, g in df.groupby('Prompt_ID'):
        if g.State.nunique() != 1 or g.Category.nunique() != 1:
            raise ValueError(f'Inconsistent state/category for {pid}.')
    issues = validate(df)
    issues.to_csv(out / 'validation_issues.csv', index=False)
    if issues.Issue.isin(['invalid', 'not_applicable_but_filled']).any():
        raise ValueError('Invalid values found. See validation_issues.csv; no invalid score was silently accepted.')
    if 'Model_Response' in df:
        missing_answers = df.Model_Response.str.strip().eq('')
        if (missing_answers & df.Legal_correctness.notna()).any():
            raise ValueError('An absent model response has a correctness score; inspect technical failures separately.')
    if args.key:
        key = normalize_metadata(load_table(args.key, 'Response Key'))
        require(key, ['Actual_model_API_ID', 'Prompt_ID', 'State', 'Category', 'Condition'])
        if key.Response_ID.duplicated().any():
            raise ValueError('Duplicate Response_ID in key.')
        k = key.set_index('Response_ID')
        if not df.Response_ID.isin(k.index).all():
            raise ValueError('Some scored response IDs are absent from the key.')
        for c in ['Prompt_ID', 'State', 'Category', 'Condition']:
            if (df[c].to_numpy() != df.Response_ID.map(k[c]).to_numpy()).any():
                raise ValueError(f'Key/scoring mismatch in {c}.')
        df['Model'] = df.Response_ID.map(k.Actual_model_API_ID)
        if df.Model.eq('').any() or df.Model.nunique() != 3:
            raise ValueError('Key must identify exactly three models with nonblank API IDs.')
        if df.duplicated(['Prompt_ID', 'Model', 'Condition']).any():
            raise ValueError('Duplicate scenario/model/condition combination.')
        models = sorted(df.Model.unique())
        expected = pd.MultiIndex.from_product([sorted(df.Prompt_ID.unique()), models, ['A', 'B', 'C']],
                                              names=['Prompt_ID', 'Model', 'Condition'])
        actual = pd.MultiIndex.from_frame(df[['Prompt_ID', 'Model', 'Condition']])
        gaps = expected.difference(actual)
        gaps.to_frame(index=False).to_csv(out / 'missing_combinations.csv', index=False)
    else:
        gaps = []
    count_ok = df.Prompt_ID.nunique() == args.expected_prompts and len(df) == args.expected_prompts * 9
    primary_missing = int(df.Legal_correctness.isna().sum())
    ready = count_ok and primary_missing == 0 and len(gaps) == 0
    coverage = {'expected_prompts': args.expected_prompts, 'observed_prompts': df.Prompt_ID.nunique(),
                'expected_responses': args.expected_prompts * 9, 'observed_responses': len(df),
                'unresolved_correctness': primary_missing, 'model_key_supplied': bool(args.key),
                'status': 'PRIMARY_ACCURACY_READY' if ready else 'PRELIMINARY_INCOMPLETE',
                'citation_and_other_metrics_unresolved': issues.groupby('Metric').size().to_dict()}
    (out / 'coverage.json').write_text(json.dumps(coverage, indent=2), encoding='utf8')
    if not ready and not args.allow_incomplete:
        raise ValueError('Input is incomplete. Inspect coverage.json and validation_issues.csv. Use --allow-incomplete for preliminary summaries only.')
    groups = [[], ['Condition'], ['State'], ['Category']]
    if args.key:
        groups += [['Model'], ['Model', 'Condition'], ['Model', 'Condition', 'State'], ['Model', 'Condition', 'Category']]
    for columns in groups:
        summarize(df, columns).to_csv(out / ('summary_' + ('_'.join(columns) or 'overall') + '.csv'), index=False)
    if args.key:
        wide = df.pivot(index='Prompt_ID', columns=['Model', 'Condition'], values='Legal_correctness')
        fair_ids = wide.dropna().index
        fair = df[df.Prompt_ID.isin(fair_ids)]
        if len(fair_ids):
            summarize(fair, ['Model', 'Condition']).to_csv(out / 'fair_matched_model_condition_summary.csv', index=False)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            bars = fair.assign(Full=fair.Legal_correctness.eq(2)).groupby(['Model', 'Condition']).Full.mean().unstack() * 100
            ax = bars.plot.bar(figsize=(10, 5), ylim=(0, 100), rot=12)
            ax.set_ylabel('Fully correct responses (%)')
            ax.set_xlabel('Model API ID')
            ax.set_title(f'Full correctness on {len(fair_ids)} common scenarios per condition')
            ax.legend(title='Condition')
            plt.tight_layout(); plt.savefig(out / 'accuracy_by_model_condition.png', dpi=180); plt.close()
        if ready and not args.allow_incomplete:
            oq, pw, matched = paired_tests(df, args.alpha)
            oq.to_csv(out / 'cochran_q_tests.csv', index=False)
            pw.to_csv(out / 'exact_mcnemar_tests.csv', index=False)
            matched.to_csv(out / 'matched_comparison_rates.csv', index=False)
    if args.agreement_scores:
        agreement(args.agreement_scores).to_csv(out / 'human_scorer_agreement.csv', index=False)
    files = {k: str(Path(v).resolve()) for k, v in [('scores', args.scores), ('key', args.key), ('agreement_scores', args.agreement_scores)] if v}
    provenance = {'inputs': {k: {'path': v, 'sha256': hashlib.sha256(Path(v).read_bytes()).hexdigest()} for k, v in files.items()},
                  'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__,
                  'alpha': args.alpha, 'Cochran_Q': 'chi-square approximation; Holm across available omnibus tests',
                  'McNemar': 'two-sided exact binomial; Holm across all planned available paired tests; significant omnibus gate',
                  'agreement': 'linear weighted kappa for 0-2 scores; original human ratings only',
                  'scope': 'Benchmark comparison; no automatic claim of a universally best or safe legal model.'}
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf8')
    print(f"{coverage['status']}: {len(df)} primary response rows; {primary_missing} unresolved correctness scores.")
    print('Results:', out.resolve())
    print('Citations are response-level classifications; no individual-citation error rate is inferred.')
    if not args.key:
        print('No private key supplied: model comparisons and model chart were skipped.')
    if not args.agreement_scores:
        print('No pre-adjudication workbook supplied: human agreement was skipped.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError) as exc:
        raise SystemExit('Analysis stopped: ' + str(exc))


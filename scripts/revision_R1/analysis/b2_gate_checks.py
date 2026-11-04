"""Gate checks for the B2 deliverables -> b2_gate_checks.json.

1. Fig. 1: make_fig1_flow_diagram.py contains no count literals (AST scan) and every number rendered in
   fig1_cohort_flow.pdf is a value of r3_5_flow_counts.json; explicit checks of fold sizes and exclusion counts.
2. Rendered PDFs (Fig. 1, Fig. 8): page count, embedded fonts, right-edge headroom of text spans.
3. Collected verifications: reader self-test (r2_6b_selftest.json), bag-size count rule (bag_sizes.json),
   flow-count reproductions (r3_5_flow_counts.json), stream completeness (r2_6b_results.json).

Usage: python -I b2_gate_checks.py
"""
import ast
import json
import re
import time
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / 'manuscript' / 'figures_new'
J = json.loads((HERE / 'r3_5_flow_counts.json').read_text(encoding='utf-8'))


def fig1_checks():
    src = (FIG / 'make_fig1_flow_diagram.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    digits_in_labels = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            s = n.value
            if n.lineno == 1 or s.startswith('#') or s.endswith(('.json', '.pdf', '.png', 'utf-8')) or \
                    re.fullmatch(r'\.\d+f', s) or 'rounding_size' in s or s.startswith('tcga_'):
                continue  # docstring, colours, file names, encodings, format specs, box style, JSON keys
            for m in re.finditer(r'\d+', s):
                digits_in_labels.append(dict(line=n.lineno, digit=m.group(0), text=ascii(s[:60])))
    f, p, t = J['flow'], J['panda'], J['tcga']
    allowed = set()

    def add(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            if float(v).is_integer():
                allowed.update({f'{int(v):,}', str(int(v))})
            allowed.add(f'{v:.1f}')
        elif isinstance(v, list):
            for x in v:
                add(x)
        elif isinstance(v, dict):
            for x in v.values():
                add(x)
    add(f)
    add(t['dx_exclusions']['n_excluded_patients'])
    for v in p['denoising']['removal_rate_per_provider'].values():
        allowed.add(f'{100 * v:.1f}')
    allowed.update({f"{min(f['fold_pct_radboud']):.0f}", f"{max(f['fold_pct_radboud']):.0f}"})
    label_digits = {'0', '1', '2', '4', '5', '8'}  # ISUP ranges 0-5 / 1-5, 'Gleason 2+4', '>= 8 WSIs' threshold
    text = fitz.open(FIG / 'fig1_cohort_flow.pdf')[0].get_text()
    nums = re.findall(r'\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?', text)
    untraceable = [x for x in nums if x not in allowed and x not in label_digits]
    fold_str = ' / '.join(f'{v:,}' for v in f['fold_sizes'])
    explicit = {
        f'fold sizes {fold_str}': fold_str in text,
        f"23-type exclusion total ({f['tcga_excluded']})": f"{f['tcga_excluded']} WSIs" in text,
        f"no Gleason pattern ({f['tcga_excluded_no_gleason']})": f"export: {f['tcga_excluded_no_gleason']}" in text,
        f"Gleason 2+4 ({f['tcga_excluded_nonstandard']})": f"Gleason 2+4: {f['tcga_excluded_nonstandard']}" in text,
        f"denoising removed ({f['denoise_removed']:,})": f"{f['denoise_removed']:,} WSIs" in text,
        f"cohort providers ({f['cohort_karolinska']:,} / {f['cohort_radboud']:,})":
            f"Karolinska {f['cohort_karolinska']:,}, Radboud {f['cohort_radboud']:,}" in text,
        f"DX {f['tcga_dx']} slides / {f['tcga_dx_patients']} patients / {f['tcga_dx_sites']} sites":
            f"{f['tcga_dx']} WSIs, {f['tcga_dx_patients']} patients" in text and f"{f['tcga_dx_sites']} sites" in text,
        f"TS {f['tcga_ts']} slides / {f['tcga_ts_patients']} patients": f"{f['tcga_ts']} WSIs, {f['tcga_ts_patients']} patients" in text,
    }
    return dict(digits_in_label_strings=digits_in_labels, n_numbers_rendered=len(nums), untraceable=untraceable,
                explicit=explicit, passed=not untraceable and all(explicit.values()))


def pdf_check(path):
    d = fitz.open(path)
    out = dict(file=path.name, pages=len(d), fonts=sorted({x[3] for pg in d for x in pg.get_fonts()}))
    worst = None
    for pg in d:
        W = pg.rect.width
        spans = [s for b in pg.get_text('dict')['blocks'] for l in b.get('lines', []) for s in l['spans'] if s['text'].strip()]
        if spans:
            h = W - max(s['bbox'][2] for s in spans)
            lo = min(s['bbox'][0] for s in spans)
            worst = h if worst is None else min(worst, h)
            out['min_left_margin_pt'] = round(lo, 1)
    out['min_right_headroom_pt'] = None if worst is None else round(worst, 1)
    out['passed'] = out['min_right_headroom_pt'] is not None and out['min_right_headroom_pt'] > 0 and out['min_left_margin_pt'] > 0
    return out


def main():
    res = dict(run=time.strftime('%Y-%m-%dT%H:%M:%S'), fig1=fig1_checks(),
               pdfs=[pdf_check(FIG / 'fig1_cohort_flow.pdf'), pdf_check(FIG / 'fig8_feature_space_shift.pdf')])
    st = HERE / 'r2_6b_selftest.json'
    if st.exists():
        s = json.loads(st.read_text(encoding='utf-8'))
        res['reader_selftest'] = dict(n_files=len(s['files']),
                                      all_counts_equal=all(x['n'] == x['n_torch'] for x in s['files']),
                                      max_abs_mean_diff=max(x['max_abs_mean_diff'] for x in s['files']),
                                      all_samples_equal=all(x['sample_equal'] for x in s['files']))
    bag = json.loads((HERE / 'bag_sizes.json').read_text(encoding='utf-8'))
    res['bag_count_rule'] = {k: v for k, v in bag['verification'].items() if isinstance(v, dict) and 'n_checked' in v}
    t, p = J['tcga'], J['panda']
    res['flow_reproductions'] = dict(
        labels_csv_ids=t['dx_exclusions']['reproduces_labels_csv_ids'],
        labels_csv_isup=t['dx_exclusions']['reproduces_labels_csv_isup'],
        denoise_kept_rows_violating_thresholds=p['denoising']['kept_rows_violating_threshold'],
        duplicate_groups_coassigned=f"{p['duplicates']['n_groups_all_members_same_fold']}/{p['duplicates']['n_groups']}",
        trained_fold_sets_equal_csv={enc: all(v['equals_csv_fold'] for v in x['retnet_bestHP_folds'].values())
                                     for enc, x in p['trained_runs_crosscheck'].items()},
        feature_and_prediction_sets_equal_labels=all(t['artefacts'][k] for k in t['artefacts'] if k.endswith('_labelled')))
    r6 = json.loads((HERE / 'r2_6b_results.json').read_text(encoding='utf-8'))
    res['r2_6b_complete'] = dict(n_in_cache=r6['meta']['n_in_cache'], n_selected=r6['meta']['n_selected'],
                                 complete=r6['meta']['n_in_cache'] == r6['meta']['n_selected'], quick=r6['meta']['quick'])
    (HERE / 'b2_gate_checks.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(dict(fig1_passed=res['fig1']['passed'], pdfs=[(x['file'], x['passed'], x['min_right_headroom_pt']) for x in res['pdfs']],
                          r2_6b_complete=res['r2_6b_complete']['complete']), indent=1))


if __name__ == '__main__':
    main()

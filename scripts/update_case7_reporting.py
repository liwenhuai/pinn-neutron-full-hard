#!/usr/bin/env python3
"""Update CASE7 reporting from the reanalysed OpenMC-referenced result sets.

Only the three current revision sources are edited. The preserved original manuscript,
legacy same-quadrature results, CASE8, and CASE10 are outside this script's scope.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / 'revision_submission'
ANALYSIS = ROOT / 'results' / 'analysis'


def load(name):
    return json.loads((ANALYSIS / name).read_text(encoding='utf-8'))


fair = load('case7_fairness_metrics.json')
controlled = load('case7_controlled_metrics.json')
comparison = load('case7_openmc_comparison.json')
assert len(fair['records']) == 48
assert len(controlled['records']) == 104
assert fair['reference']['k_eff'] == controlled['reference']['k_eff'] == comparison['openmc_k_eff']


def percent(dataset, arm, metric):
    return 100 * dataset['summaries'][arm]['metrics'][metric]['mean']


def fixed(value):
    return f'{value:.3f}'


fair_arms = {
    'hard_ie_original': ('9.645', '14.412'),
    'hard_ie_narrow_matched': ('7.363', '13.004'),
    'hard_ie_discrete_additive': ('9.540', '15.020'),
    'hard_ie_discrete_multiplicative': ('11.018', '16.589'),
    'hard_char_original': ('376.448', '58.115'),
    'soft_original': ('60.659', '302.198'),
    'soft_wide_matched': ('61.180', '393.477'),
    'soft_wide_inner400': ('49.998', '272.159'),
    'soft_adaptive': ('21.581', '45.375'),
    'soft_w20': ('7.864', '15.122'),
    'soft_w2000': ('16.612', '44.410'),
    'soft_norm': ('7.953', '22.580'),
}
controlled_arms = {
    'without_nodal_interpolation': ('29.273', '45.333'),
    'without_vacuum_correction': ('31.695', '30.320'),
    'without_reflective_mapping': ('10.428', '16.160'),
    'single_fixed_source': ('78.321', '31.433'),
    'previous_network_source': ('11.314', '17.095'),
    'initial_flux_zeros': ('4.097', '8.773'),
    'initial_flux_checkerboard': ('8.954', '15.046'),
    'initial_flux_linear': ('10.950', '16.465'),
    'initial_flux_random': ('11.578', '17.205'),
    'initial_k_0.5': ('8.301', '14.364'),
    'initial_k_1.5': ('12.047', '18.227'),
    'damping_0.1': ('26.141', '16.648'),
    'damping_0.3': ('9.996', '15.697'),
    'damping_0.6': ('9.270', '15.640'),
    'damping_1.0': ('5.797', '11.692'),
    'leakage_samples_500': ('11.518', '17.118'),
    'leakage_samples_2000': ('9.725', '15.442'),
    'underconverged_inner_20': ('57.820', '30.093'),
    'underconverged_inner_50': ('26.140', '28.153'),
}

numeric_replacements = {}
for dataset, arms in ((fair, fair_arms), (controlled, controlled_arms)):
    for arm, (old_k, old_flux) in arms.items():
        assert arm in dataset['summaries'], arm
        numeric_replacements[old_k] = fixed(percent(dataset, arm, 'absolute_k_relative_error'))
        numeric_replacements[old_flux] = fixed(percent(dataset, arm, 'normalized_flux_relative_l2'))

# The response gives Hard-CHAR time with two decimals; the physical timing is unchanged,
# so only the rounded mean is retained as-is.

for arm, old_pair in {
    'soft_original': (('43.818', '77.501'), ('123.617', '480.779')),
    'hard_ie_original': (('8.093', '11.198'), ('13.049', '15.775')),
    'soft_w20': (('1.324', '14.404'), ('8.918', '21.326')),
}.items():
    for metric, (lower, upper) in zip(('absolute_k_relative_error', 'normalized_flux_relative_l2'), old_pair):
        stats = fair['summaries'][arm]['metrics'][metric]
        numeric_replacements[lower] = fixed(100 * stats['t95_lower'])
        numeric_replacements[upper] = fixed(100 * stats['t95_upper'])

reference_replacements = {
    'main_EAAI.tex': {
        'controlled CASE7 comparisons and component/source-iteration ablations against a high-order reference':
            'controlled CASE7 comparisons and component/source-iteration ablations against an independent OpenMC reference',
        'A conservative product-$S_{32}$ reference on an $80^3$ mesh and an independent OpenMC comparison provide the primary CASE7 accuracy assessment.':
            'An independent OpenMC $100^3$ result provides the reference for the controlled CASE7 errors, while a product-$S_{32}$ calculation on an $80^3$ mesh supplies deterministic convergence and conservation checks.',
        'A high-order discrete-ordinates deterministic reference and an independent Monte Carlo calculation differ by approximately $1.2\\times10^{-4}$ in absolute multiplication factor and by 0.302\\% in normalized-flux relative Euclidean-norm error.':
            'A high-order discrete-ordinates deterministic calculation and an independent Monte Carlo result differ by approximately $7.7\\times10^{-5}$ in absolute multiplication factor and by 0.6060\\% in normalized-flux relative Euclidean-norm error.',
        'The independent archived CASE7 $100^3$ OpenMC file gives $k=0.4835279267$ with standard error $2.1293\\times10^{-5}$. The deterministic-minus-OpenMC difference is $-11.9891$ pcm ($-2.7225$ OpenMC standard errors), and the unit-mean normalized-flux relative $L_2$ difference is 0.3020\\%.':
            'The independent archived CASE7 $100^3$ OpenMC file gives $k=0.4835466404$ with standard error $4.0456\\times10^{-5}$. The deterministic-minus-OpenMC difference is $-15.8588$ pcm ($-1.8955$ OpenMC standard errors), and the unit-mean normalized-flux relative $L_2$ difference is 0.6060\\%.',
        'and evaluates all cases against the product-$S_{32}$ reference.':
            'and evaluates all cases against the OpenMC $100^3$ reference.',
        'Controlled CASE7 comparison against the product-$S_{32}$ reference.':
            'Controlled CASE7 comparison against the OpenMC $100^3$ reference.',
        'The controlled CASE7 results use a different budget and independent $S_{32}$ reference and therefore appear separately':
            'The controlled CASE7 results use a different budget and the independent OpenMC reference and therefore appear separately',
        'Their eigenvalues differ by approximately 12 pcm and their normalized flux fields by 0.3020\\% relative $L_2$.':
            'Their eigenvalues differ by approximately 15.859 pcm and their normalized flux fields by 0.6060\\% relative $L_2$.',
        'The independent product-$S_{32}$ deterministic and OpenMC references differ by approximately 12 pcm in $k$ and 0.3020\\% in normalized flux relative $L_2$,':
            'The independent product-$S_{32}$ deterministic and OpenMC calculations differ by approximately 15.859 pcm in $k$ and 0.6060\\% in normalized flux relative $L_2$,',
    },
    'supplementary_material.tex': {
        'Table~\\ref{tab:s3_fair} uses the common 20-by-200 protocol and the product-$S_{32}$ reference.':
            'Table~\\ref{tab:s3_fair} uses the common 20-by-200 protocol and the OpenMC $100^3$ reference.',
        'The archived CASE7 $100^3$ OpenMC result gives $k=0.4835279267209846$ with standard error $2.1293212783\\times10^{-5}$. Relative to this result, the selected deterministic reference differs by $-11.9891408$ pcm, or $-2.7225$ OpenMC standard errors. Each flux field was normalized to unit arithmetic mean on the common cell-centered grid; the relative $L_2$ difference is 0.0030203915 (0.3020\\%). Region-wise relative $L_2$ differences range from 0.22097\\% to 0.48895\\%.':
            'The archived CASE7 $100^3$ OpenMC result gives $k=0.4835466404116936$ with standard error $4.0456015236\\times10^{-5}$. Relative to this result, the selected deterministic calculation differs by $-15.8587669$ pcm, or $-1.8955$ OpenMC standard errors. Each flux field was normalized to unit arithmetic mean on the common cell-centered grid; the relative $L_2$ difference is 0.0060597146 (0.6060\\%). Region-wise relative $L_2$ differences range from 0.45925\\% to 0.95139\\%.',
        'Table~\\ref{tab:s5_components} uses the same reference and basic protocol.':
            'Table~\\ref{tab:s5_components} uses the same OpenMC reference and basic protocol.',
    },
    'response_to_reviewers.tex': {
        'An independent archived CASE7 $100^3$ OpenMC result gives $k=0.4835279267$ with standard error $2.1293\\times10^{-5}$. The deterministic-minus-Monte-Carlo difference is $-11.9891$ pcm, or $-2.7225$ Monte Carlo standard errors; normalized-flux relative $L_2$ difference is 0.3020\\%.':
            'An independent archived CASE7 $100^3$ OpenMC result gives $k=0.4835466404$ with standard error $4.0456\\times10^{-5}$. The deterministic-minus-Monte-Carlo difference is $-15.8588$ pcm, or $-1.8955$ Monte Carlo standard errors; normalized-flux relative $L_2$ difference is 0.6060\\%. All controlled PINN errors and intervals were recomputed against this OpenMC field.',
        'and the whole-domain value of 0.3020\\%.':
            'and the whole-domain value of 0.6060\\%.',
        'The archived CASE7 $100^3$ OpenMC result gives $k=0.4835279267\\pm0.0000212932$ (standard error), a deterministic difference of $-11.9891$ pcm, and a normalized-flux relative $L_2$ difference of 0.3020\\%.':
            'The archived CASE7 $100^3$ OpenMC result gives $k=0.4835466404\\pm0.0000404560$ (standard error), a deterministic difference of $-15.8588$ pcm, and a normalized-flux relative $L_2$ difference of 0.6060\\%.',
        'The deterministic and OpenMC eigenvalues differ by approximately 12 pcm and the normalized flux fields by 0.3020\\% relative $L_2$.':
            'The deterministic and OpenMC eigenvalues differ by approximately 15.859 pcm and the normalized flux fields by 0.6060\\% relative $L_2$.',
    },
}

report = {'numeric_replacements': numeric_replacements, 'files': {}}
for filename in ('main_EAAI.tex', 'supplementary_material.tex', 'response_to_reviewers.tex'):
    path = SUB / filename
    text = path.read_text(encoding='utf-8')
    counts = {}
    for old, new in numeric_replacements.items():
        count = text.count(old)
        if count:
            text = text.replace(old, new)
            counts[old] = count
    for old, new in reference_replacements[filename].items():
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f'{filename}: expected exactly one reference passage, found {count}: {old[:100]}')
        text = text.replace(old, new)
    path.write_text(text, encoding='utf-8')
    report['files'][filename] = {'numeric_replacement_counts': counts,
                                'reference_passages_replaced': len(reference_replacements[filename])}

report['reference'] = {
    'path': fair['reference']['path'], 'k_eff': fair['reference']['k_eff'],
    'standard_error': comparison['openmc_keff_std'],
    'deterministic_minus_openmc_pcm': comparison['deterministic_minus_openmc_pcm'],
    'deterministic_minus_openmc_standard_errors': comparison['deterministic_minus_openmc_in_openmc_std'],
    'normalized_flux_relative_l2': comparison['normalized_flux_relative_l2'],
}
report['scope'] = {'fairness_records': len(fair['records']), 'controlled_records': len(controlled['records']),
                   'pinn_training_rerun': False, 'case8_modified': False, 'case10_modified': False,
                   'original_preserved_modified': False}
out = ROOT / 'reference_update_20261225' / 'reporting_update_audit.json'
out.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report['scope'], indent=2))
print('Wrote', out)

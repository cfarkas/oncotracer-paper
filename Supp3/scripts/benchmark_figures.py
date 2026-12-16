"""Display groups and figure helpers for the cell-fraction benchmarks."""
from matplotlib import pyplot as plt

from blood_ensembles import CANDIDATES
from score import CONSENSUS, EXTERNAL, FULL, UNSEEN


# Use a single, unique figure abbreviation for every scored estimator.
ACRONYMS = {
    'blood_region_transformer':'XAttn', 'tuned_bulk_vae':'bVAE-t', 'syto_lookup':'Syto', 'lookup_em':'Syto-EM',
    'NNLS_incumbent': 'O-NNLS', 'NNLS_same_pool': 'MR-NNLS', 'NNLS_reproducible': 'SM-NNLS',
    'NNLS_platform_offset': 'PA-NNLS', 'encoder_decoder': 'ED', 'encoder_decoder_targeted': 'T-ED',
    'encoder_decoder_selected_NNLS': 'EG-NNLS', 'BRM_NN_hybrid': 'BRM-NN', 'BRM': 'BRM',
    'bulk_vae': 'bVAE', 'adult_bulk_vae': 'aVAE', 'upstream_methylvi': 'MethylVI',
    'read_counts': 'RC', 'attention_combined': 'R-ATT', 'site_attention_separate': 'S-ATT2',
    'regional_encoder': 'R-ED', 'same_panel_NNLS': 'P-NNLS', 'site_attention_combined': 'S-ATT1',
    'site_NNLS_combined': 'S-NNLS1', 'site_NNLS_separate': 'S-NNLS2',
    'QP_simplex': 'QP', 'NNLS_depth': 'DW-NNLS', 'NNLS_uniform': 'UW-NNLS', CONSENSUS: 'EB50',
    'weighted_pair': 'EB-fit', 'weighted_brm_nnls': 'BN-fit', 'weighted_brm_vae': 'BV-fit',
    'weighted_ed_brm_nnls': 'EBN-fit', 'weighted_ed_brm_vae': 'EBV-fit', 'weighted_brm_nnls_vae': 'BNV-fit',
    'balanced_consensus': '4-EQ', 'weighted_consensus': '4-FIT', 'shrunk_consensus': '4-MID',
}
ATLAS_TEST = 'within_atlas_evaluation'
CLASS_PANELS = (
    ('Blood · pooled folds', FULL, 'outer_pooled'),
    ('Blood · independent study', FULL, EXTERNAL),
    ('Blood · unseen donors', FULL, UNSEEN),
    ('Brain · Tian atlas', 'CNS · Tian7', ATLAS_TEST),
    ('Brain · Zhou atlas', 'CNS · Zhou38', ATLAS_TEST),
)


def cns_comparison(selected, candidates):
    """Show the clinical fit and the previous depth-weighted control on the same cases."""
    for comparator in ('NNLS_depth', 'QP_simplex', 'NNLS_uniform'):
        if comparator != selected and comparator in candidates:
            return selected, comparator
    raise ValueError('Missing paired CNS comparison')


def leading_methods(summary, panel, candidates=None):
    """Rank only matched pooled folds. External and atlas results do not choose these rows."""
    rows = summary[(summary.panel == panel) & (summary.partition == 'outer_pooled')]
    if candidates is not None:
        rows = rows[rows.method.isin(candidates)]
        if set(rows.method) != set(candidates):
            raise ValueError(f'Missing display candidates in {panel}')
    if rows.method.duplicated().any() or len(rows) < 3:
        raise ValueError(f'Expected at least three distinct methods in {panel}')
    ranked = rows.assign(error=rows.mean_TV_pp.round(9), f1=rows.macro_f1.round(9),
                         components=[2 if m == CONSENSUS else len(CANDIDATES.get(m, (m,))) for m in rows.method])
    return ranked.sort_values(['error', 'f1', 'components', 'method'],
                              ascending=[True, False, True, True]).method.iloc[:3].tolist()


def blood_shortlist(summary, decision):
    """Compare components, the best standalone, NNLS and blend, and the clinical choice."""
    blends = {CONSENSUS, *CANDIDATES}
    singles = set(summary.loc[summary.panel == FULL, 'method']) - blends
    baseline = leading_methods(summary, FULL, {m for m in singles if m.startswith('NNLS_')})[0]
    # Keep the historical winners for a like-for-like comparison and display the regional challenger explicitly.
    best_single = leading_methods(summary, FULL, singles - {'blood_region_transformer','tuned_bulk_vae'})[0]
    best_other_blend = leading_methods(summary, FULL, blends - {decision['blood']})[0]
    components = [m for m, w in decision['selected_blood_weights'].items() if w > 0]
    return list(dict.fromkeys([*components, baseline, 'NNLS_incumbent', best_single, 'blood_region_transformer', best_other_blend, decision['blood']]))


def class_counts(summary):
    records = []
    for label, panel_name, partition in CLASS_PANELS:
        values = summary[(summary.panel == panel_name) & (summary.partition == partition)]
        counts = values[['classes_with_positives', 'classes_tested']].drop_duplicates()
        if len(counts) != 1:
            raise ValueError(f'Inconsistent class counts in {panel_name} / {partition}')
        present, tested = map(int, counts.iloc[0])
        records.append((label, present, tested))
    return records


def text(fig, x, y, value, sz=9, **kw):
    return fig.text(x, y, value, fontsize=sz, ha=kw.pop('ha', 'left'),
                    va=kw.pop('va', 'center'), **kw)


def panel(fig, letter, x, y, title):
    text(fig, x, y, letter, 14.5, fontweight='bold').set_gid('panel-' + letter)
    text(fig, x + .035, y, title, 11, fontweight='bold')


def export_figure(fig, stem, dpi):
    files = []
    for extension in ('pdf', 'svg', 'png'):
        target = stem.with_suffix('.' + extension)
        temporary = target.with_suffix('.tmp')
        fig.savefig(temporary, format=extension, dpi=dpi)
        temporary.replace(target)
        files.append(target)
    plt.close(fig)
    return files


def companion_directory(out):
    """Keep a custom proofing destination separate from the manuscript exports."""
    return out.with_name('Supp4') if out.name == 'Supp3' else out / 'Supp4'

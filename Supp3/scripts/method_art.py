"""Publication labels and colors shared by the two cell-fraction supplements."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Fig4/read_attention'))
from blood_ensembles import LABELS as ENSEMBLE_LABELS
from matplotlib.colors import to_rgb

INK = '#182D37'
MUTED = '#475E68'
TEAL = '#00816B'
BLUE = '#236BB1'
RUBY = '#B74568'
ORANGE = '#C86125'
PURPLE = '#7456AB'
SHORT = {
    'blood_region_transformer':'Regional cross-attention', 'tuned_bulk_vae':'Tuned bulk variational autoencoder',
    'syto_lookup':'Syto soft-label lookup', 'lookup_em':'Syto lookup with EM mixture estimation',
    'NNLS_incumbent': 'Original NNLS',
    'NNLS_same_pool': 'Matched-reference NNLS',
    'NNLS_reproducible': 'Reproducible-marker NNLS',
    'NNLS_platform_offset': 'Platform-adjusted NNLS',
    'encoder_decoder_selected_NNLS': 'Encoder-gated NNLS',
    'BRM': 'Bayesian read mixture',
    'BRM_NN_hybrid': 'Bayesian + neural correction',
    'encoder_decoder': 'Supervised encoder–decoder',
    'encoder_decoder_targeted': 'Targeted encoder–decoder',
    'bulk_vae': 'Bulk variational autoencoder',
    'adult_bulk_vae': 'Adult-reference bulk VAE',
    'upstream_methylvi': 'MethylVI + fraction readout',
    'read_counts': 'Per-molecule counts',
    'attention_combined': 'Combined CpG attention',
    'attention_separate': 'Separate CpG attention',
    'site_attention_separate': 'Separate-site attention',
    'encoder_BRM_consensus': '50:50 consensus',
}
SHORT.update(ENSEMBLE_LABELS)
SHORT.update(QP_simplex='Sum-to-one quadratic fit', NNLS_depth='Depth-weighted NNLS', NNLS_uniform='Uniform-weight NNLS')
SHORT.update(regional_encoder='Regional encoder–decoder',same_panel_NNLS='Matched-panel NNLS',
             site_NNLS_combined='NNLS · combined sites',site_NNLS_separate='NNLS · separate sites',
             site_attention_combined='Attention · combined sites',site_attention_separate='Attention · separate sites')


def light(c,f=.86):
    return tuple((1-f)*np.array(to_rgb(c))+f)

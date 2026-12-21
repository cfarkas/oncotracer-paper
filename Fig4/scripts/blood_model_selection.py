"""Files protected during a Figure 4 build and the selected cohort check."""

from cohort_publication import validate_display

__all__ = ["FILES", "validate_display"]

FILES = ['Figure_4.pdf','Figure_4.svg','Figure_4.png','Supplementary_Table_Figure_4.csv','index.html',
         'legends/Figure_4_caption.txt','provenance/active_blood_model.json','provenance/blood_model_display.json',
         'provenance/rendering.json','provenance/validation.json','provenance/paper_methylation_update.json',
         'source_data/blood_model_update/patient_projections.tsv','source_data/blood_model_update/nnls_per_reference_fit.tsv',
         'source_data/blood_model_update/cell_palette.tsv','source_data/figure4_displayed_compositions.tsv',
         'source_data/figure4_methylation_landscape.tsv','cache/figure4_text_bbox.html']

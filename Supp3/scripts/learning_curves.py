"""Read measured learning curves for the shortlist from the original fit records."""
import json
from reference_refit import result_path

import numpy as np
import pandas as pd

from benchmark_figures import ACRONYMS
from score import FULL, OUTER
from transformer_results import METHOD, experiment, training_trace


def read_histories(paper, run, history, methods):
    """Keep the final training run and the three fold refits individually identifiable."""
    records = []

    def add(method, partition, stage, metric, epochs, values, source):
        epochs = list(epochs)
        values = list(values)
        if epochs != list(range(1, len(epochs) + 1)) or len(values) != len(epochs) or not np.isfinite(values).all():
            raise ValueError(f'Incomplete {metric} history for {method} in {partition}')
        for epoch, value in zip(epochs, values):
            records.append((method, ACRONYMS[method], partition, stage, metric, epoch, value, source))

    for method in methods:
        for partition in [*OUTER, 'final']:
            if method == METHOD:
                data = training_trace(paper, partition)
                add(method, partition, 'model_fit', 'training_loss', range(1,len(data)+1), data, str((experiment(paper)/'model_lock.json').relative_to(paper)))
            elif method in ('bulk_vae', 'adult_bulk_vae'):
                data = history[(history.panel == FULL) & (history.method == method) &
                               (history.partition == partition) & (history.stage == 'fit')].sort_values('epoch')
                if data.empty or data.source.nunique() != 1:
                    raise ValueError(f'Missing VAE fit for {method} in {partition}')
                add(method, partition, 'model_fit', 'training_loss', data.epoch, data.training_loss, data.source.iloc[0])
            elif method in ('encoder_decoder', 'encoder_decoder_targeted', 'BRM_NN_hybrid'):
                hybrid = method == 'BRM_NN_hybrid'
                source = run / 'models' / partition / ('hybrid.json' if hybrid else 'encoder_decoder.json')
                source = result_path(source)
                fit = json.loads(source.read_text())
                path = str(source.relative_to(paper))
                if not hybrid:
                    refit = fit[method]['final_history']
                    add(method, partition, 'model_fit', 'training_loss', [r['epoch'] for r in refit],
                        [r['train_loss'] for r in refit], path)
                inner = fit['history'] if hybrid else fit[method]['inner_history']
                epochs = [r['epoch'] for r in inner]
                if not hybrid:
                    add(method, partition, 'inner_tuning', 'training_loss', epochs,
                        [r['train_loss'] for r in inner], path)
                add(method, partition, 'inner_tuning', 'validation_error_pp', epochs,
                    [100 * r['validation_mean_TV'] for r in inner], path)
    return pd.DataFrame(records, columns=['method', 'acronym', 'partition', 'stage', 'metric', 'epoch', 'value', 'source'])

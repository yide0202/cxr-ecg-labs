"""Fixed U13 direct controls; zero search, no validation-driven additions."""
from copy import deepcopy
from experiment_spec import COMMON
from runtime import SEEDS,COMBINATIONS

def configs():
    catalog=[]
    definitions=[('combination_'+code,'combination_specific',code) for code in COMBINATIONS]
    definitions += [('medfuse_style','medfuse_style',None),('drfuse_style','drfuse_style',None)]
    for name,family,code in definitions:
        for i,seed in enumerate(SEEDS,1):
            c=deepcopy(COMMON);label=f'seed{i:02}';run_id=name+'_'+label
            for unused in ['layers','heads','ff_multiplier','norm_first','encoder_lrs','freeze_epochs']:
                c.pop(unused,None)
            folder={'combination_specific':'combination_specific_runs','medfuse_style':'medfuse_style_runs',
                'drfuse_style':'direct_missing_baseline_runs'}[family]
            c.update(stage=13,candidate_id=name,family=family,seed=seed,seed_label=label,run_id=run_id,
                run_relpath=f'06_runs/{folder}/{run_id}',combination=code,proposed=code is None,
                consistency='none',lambda_cons=0.,teacher_source=None,
                selection='validation_combination_AUPRC' if code else 'validation_macro7_AUPRC',
                source_roles=['C2','E0','Labs'],model_choice='fixed_direct_baseline_no_search')
            if family=='medfuse_style':c.update(dropout=0.,lstm_layers=1,lstm_hidden=128,lstm_dropout=0.)
            if family=='drfuse_style':c.update(loss='DrFuseStyleComposite',dropout=0.,shared_projection=[128,256,128,128],
                auxiliary_bce_weight=1.,orthogonality_weight=1.,alignment_weight=1.,ranking_weight=1.,
                alignment='author_positive_event_sigmoid_JSD_pair_mask_corrected',
                alignment_reduction='valid_row_mean_then_active_pair_mean',
                ranking_reduction='valid_row_mean_then_active_pair_mean',ranking_margin=0.,
                distinct_aux_reduction='sum_of_available_modality_valid_row_means',
                orthogonality_reduction='sum_of_available_modality_valid_row_means')
            catalog.append(c)
    return catalog

def templates():
    return dict(status='FIXED_U13_NO_SEARCH',evaluation_type='real_gt',configs=configs(),
        training_count=45,seeds=SEEDS,combination_models=35,medfuse_style=5,drfuse_style=5,
        zero_fill='15 inference adapters over frozen formal U10 checkpoints; zero additional training',
        max_epochs_total=2250,validation_for_training_control_only=True,test_access=False,
        U11='reuse unchanged original frozen masks; no per-method resampling',
        model_selection=False)

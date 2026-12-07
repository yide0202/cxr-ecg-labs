"""User-locked final fitting; no search or winner selection."""
from copy import deepcopy
from runtime import SEEDS
COMMON=dict(d=128,layers=2,heads=4,dropout=.1,ff_multiplier=2,norm_first=True,
    family='transformer',strategy='frozen',initialization='random',proposed=False,
    cxr='C2',batch_size=16,precision='float32',augmentation=False,optimizer='Adam',lr=1e-4,
    betas=[.9,.999],weight_decay=0.,encoder_lrs=dict(cxr=2.951e-6,ecg=1e-4,labs=1e-4),
    loss='BCEWithLogitsLoss',pos_weight=1.,max_epochs=50,min_epochs=5,patience=15,
    min_delta=0.,freeze_epochs=2,gradient_clip=1.,scheduler='ReduceLROnPlateau',
    scheduler_mode='max',scheduler_factor=.5,scheduler_patience=10,threshold=.5,
    sample_distribution='full50',consistency='none',lambda_cons=0.,missing_mode='hard',
    selection='validation_AUPRC',num_workers=0,test_access=False)

def configs():
    result=[]
    for family,name in [('concat','complete_concat'),('weighted','weighted_fusion'),('transformer','complete_transformer')]:
        for i,seed in enumerate(SEEDS,1):
            c=deepcopy(COMMON);label=f'seed{i:02}';run_id=f'{name}_{label}'
            c.update(stage=10,candidate_id=name,run_id=run_id,seed=seed,seed_label=label,
                family=family,run_relpath=f'06_runs/complete_runs/{name}/{run_id}',
                reference_role='primary_full_reference' if family=='weighted' else 'secondary_baseline')
            result.append(c)
    for name,weight in [('proposed',.1),('proposed_no_consistency',0.)]:
        for i,seed in enumerate(SEEDS,1):
            c=deepcopy(COMMON);label=f'seed{i:02}';run_id=f'{name}_{label}'
            folder='proposed_runs' if weight else 'consistency_ablation_runs'
            c.update(stage=12,candidate_id=name,run_id=run_id,seed=seed,seed_label=label,
                proposed=True,consistency='mse',lambda_cons=weight,selection='validation_macro7_AUPRC',
                run_relpath=f'06_runs/{folder}/{run_id}',teacher_run_id=f'weighted_fusion_{label}',
                teacher_source='formal_weighted_full_reference')
            result.append(c)
    return result

def templates():
    return dict(status='FIXED_CONFIGURATION_NO_SEARCH',configs=configs(),seeds=SEEDS,
        new_trainings=25,maximum_new_epochs=1250,primary_full_reference='weighted_fusion',
        checkpoint_selection='validation AUPRC descending; exact tie Brier ascending',
        test_access=False,teacher_mapping='same seed formal Weighted only',
        configuration_source='User final-fit instruction; development search complete')

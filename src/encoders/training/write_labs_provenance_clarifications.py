"""Non-mutating correction note for stale human-readable variant recipe prose."""
import json
import yaml
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    plan=json.loads((ROOT/'05_configs/labs_model_selection_plan.json').read_text())
    records=[]
    for variant in plan['variants']:
        run=ROOT/'06_runs'/variant['run_id'];path=run/'config.yaml'
        cfg=yaml.safe_load(path.read_text())
        dimensions=list(cfg['input_shape'])+[cfg['hidden_dim']]*cfg['hidden_layers']+[1]
        loss=(f"torchvision.ops.sigmoid_focal_loss(alpha={cfg['focal_alpha']}, gamma={cfg['focal_gamma']}, reduction='mean'); no additional pos_weight"
            if cfg['loss']=='official_sigmoid_focal' else f"torch.nn.BCEWithLogitsLoss(pos_weight={cfg['pos_weight']})")
        records.append(dict(run_id=variant['run_id'],run_config_sha256=digest(path),
            scope='Corrects descriptive recipe_basis prose only. Executable YAML fields and original training artifacts are unchanged.',
            architecture=dict(implementation='Unmodified official RTDL MLP',dimensions=dimensions,
                hidden_layers=cfg['hidden_layers'],total_linear_layers=cfg['total_linear_layers'],
                hidden_activation='ReLU',dropout=cfg['dropout']),
            training_loss=loss,optimizer=cfg['optimizer'],learning_rate=cfg['learning_rate'],
            weight_decay=cfg['weight_decay'],batch_size=cfg['batch_size'],amp=cfg['amp'],
            selection_metric=cfg['selection_metric'],test_used=False))
    target=ROOT/'01_inventory/u09/labs_audit/recipe_basis_clarifications.json'
    if target.exists():raise FileExistsError('Clarification record already exists')
    write_json(target,dict(issue='Variant recipe_basis prose was inherited before applying variant changes.',
        remedy='This keyed companion record describes the executed parameters. Preserve historical YAMLs, model weights, predictions and hashes. Future prose must be generated from final executable fields.',
        training_affected=False,original_files_modified=False,runs=records))
    print(json.dumps(dict(status='DOCUMENTATION_CLARIFIED',runs=len(records),path=str(target))),flush=True)

if __name__=='__main__':main()

"""Read frozen or corrected results without importing torch or fitting models."""
from pathlib import Path
import pandas as pd


def joint_report(output_dir):
    root = Path(output_dir)
    records = []
    for summary in sorted(root.glob('summary_*.csv')):
        run_id = summary.stem.removeprefix('summary_')
        for row in pd.read_csv(summary).to_dict('records'):
            row['run_id'] = run_id
            tag = f"{run_id}_{int(row['seed'])}_{int(row['training_patients'])}_{row['condition']}"
            clinical = root / f'clinical_{tag}.csv'
            if clinical.exists():
                for metric in pd.read_csv(clinical).to_dict('records'):
                    row[metric['attacker'] + '_accuracy'] = metric['accuracy']
                    row[metric['attacker'] + '_log_loss'] = metric['log_loss']
            attacks = root / f'attacks_{tag}.csv'
            if attacks.exists():
                table = pd.read_csv(attacks)
                # Include only calibrated attacks with passing controls. Direct
                # cosine has no calibration control and is reported separately.
                passing = table['raw_control_passed'].astype(str).str.lower().eq('true')
                valid = table[(table['status'] == 'ok') & passing]
                row['worst_validated_linkage'] = valid['linkage_rate'].max()
                row['worst_normalized_advantage'] = valid['normalized_advantage'].max()
                row['failed_control_rows'] = int(table['raw_control_passed'].astype(str).str.lower().eq('false').sum())
                direct = table[table['attack'] == 'direct_cosine']
                row['worst_direct_linkage'] = direct['linkage_rate'].max()
                for knowledge in ['none', 'clinical_observation', 'age_group']:
                    subset = valid[valid['knowledge'] == knowledge]
                    row['worst_linkage_' + knowledge] = subset['linkage_rate'].max()
            records.append(row)
    return pd.DataFrame(records)

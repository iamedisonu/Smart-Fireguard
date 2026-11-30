"""A temporally held-out scikit-learn baseline on verified FireCube observations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fireguard.data.firecube import DEFAULT_SUBSET, FEATURES, SOURCE_DOI, sha256_file


def verify_subset(path: Path) -> dict:
    manifest = json.loads(path.with_suffix('.provenance.json').read_text())
    if manifest.get('source_doi') != SOURCE_DOI:
        raise ValueError('Training requires the official FireCube source provenance')
    if manifest.get('subset_sha256') != sha256_file(path):
        raise ValueError('FireCube subset checksum does not match its provenance')
    return manifest


def next_day_rows(cube) -> pd.DataFrame:
    """Features at t; burned-footprint hazard label at t+1. Gaps and missing values are excluded."""
    dates = cube.time.values.astype('datetime64[D]')
    chunks = []
    xx,yy = np.meshgrid(cube.x.values,cube.y.values)
    for i in range(len(dates)-1):
        target_date = dates[i+1]
        date_text = str(target_date)
        if dates[i+1]-dates[i] != np.timedelta64(1,'D'):
            continue
        if not ('07-01'<=date_text[5:10]<='08-28'):
            continue
        values = {name:np.asarray(cube[name].isel(time=i).values,dtype='float32').ravel() for name in FEATURES}
        label = cube['burned_areas'].isel(time=i+1).values.ravel()
        valid = np.isfinite(label) & np.isin(label,[0,1])
        for value in values.values():
            valid &= np.isfinite(value)
        if not valid.any():
            continue
        frame = pd.DataFrame({name:value[valid] for name,value in values.items()})
        frame['target'] = label[valid].astype('int8')
        frame['feature_date'] = dates[i]
        frame['target_date'] = target_date
        frame['longitude'] = xx.ravel()[valid]
        frame['latitude'] = yy.ravel()[valid]
        chunks.append(frame)
    if not chunks:
        raise ValueError('No complete next-day FireCube examples')
    return pd.concat(chunks,ignore_index=True)


def temporal_splits(frame: pd.DataFrame) -> dict[str,pd.DataFrame]:
    years = pd.DatetimeIndex(frame['target_date']).year
    return {'train':frame[(years>=2017)&(years<=2019)],
            'validation':frame[years==2020], 'test':frame[years==2021]}


def sampled_training(frame: pd.DataFrame, *, negative_limit: int = 60000) -> pd.DataFrame:
    positives = frame[frame['target']==1]
    negatives = frame[frame['target']==0]
    if positives.empty or negatives.empty:
        raise ValueError('Training subset needs both burned-footprint and non-fire examples')
    return pd.concat([positives,negatives.sample(n=min(len(negatives),negative_limit),random_state=42)]).sample(frac=1,random_state=42)


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
    predicted = scores>=threshold
    both = len(np.unique(labels))==2
    return {'rows':len(labels),'positive_cells':int(labels.sum()),'prevalence':float(labels.mean()),
            'average_precision':float(average_precision_score(labels,scores)) if both else None,
            'roc_auc':float(roc_auc_score(labels,scores)) if both else None,
            'precision':float(precision_score(labels,predicted,zero_division=0)),
            'recall':float(recall_score(labels,predicted,zero_division=0)),
            'f1':float(f1_score(labels,predicted,zero_division=0)),
            'confusion_matrix_tn_fp_fn_tp':confusion_matrix(labels,predicted,labels=[0,1]).ravel().tolist()}


def train_baseline(path: Path = DEFAULT_SUBSET, output: Path = Path('reports/firecube')) -> dict:
    import joblib
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import precision_recall_curve
    import xarray as xr

    manifest = verify_subset(path)
    with xr.open_dataset(path,engine='h5netcdf') as cube:
        if cube.attrs.get('source_doi') != SOURCE_DOI:
            raise ValueError('Unexpected NetCDF source DOI')
        feature_units = {name:str(cube[name].attrs.get('units','not declared')) for name in FEATURES}
        frame = next_day_rows(cube)
    splits = temporal_splits(frame)
    for name,data in splits.items():
        print(f'{name}: {len(data):,} observations, {int(data.target.sum())} positive cells',flush=True)
        if data.empty:
            raise ValueError(f'No {name} data available')
    training = sampled_training(splits['train'])
    model = RandomForestClassifier(n_estimators=80,max_depth=12,min_samples_leaf=8,
                                   class_weight='balanced_subsample',max_features='sqrt',
                                   random_state=42,n_jobs=2)
    model.fit(training[list(FEATURES)],training['target'])
    validation_scores = model.predict_proba(splits['validation'][list(FEATURES)])[:,1]
    labels = splits['validation']['target'].to_numpy()
    if len(np.unique(labels))==2:
        precision,recall,thresholds = precision_recall_curve(labels,validation_scores)
        f1 = np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
        threshold = float(thresholds[np.argmax(f1[:-1])])
    else:
        threshold = .5
    test_scores = model.predict_proba(splits['test'][list(FEATURES)])[:,1]
    metrics = {'validation':evaluate(labels,validation_scores,threshold),
               'test':evaluate(splits['test']['target'].to_numpy(),test_scores,threshold)}
    beat_reference = metrics['test']['average_precision'] is not None and metrics['test']['average_precision']>metrics['test']['prevalence']
    evaluation_status = 'Experimental; not validated' if beat_reference else 'Below reference baseline'
    output.mkdir(parents=True,exist_ok=True)
    model_path = output/'risk-baseline.joblib'
    joblib.dump({'model':model,'features':FEATURES,'decision_threshold':threshold,
                 'source_doi':SOURCE_DOI,'subset_sha256':manifest['subset_sha256'],
                 'evaluation_status':evaluation_status,'guidance_ready':False},model_path)
    # A complete held-out day, with real coordinates, for reproducible inference review.
    prediction_date = splits['test']['target_date'].max()
    selected = splits['test']['target_date']==prediction_date
    predictions = splits['test'].loc[selected,['feature_date','target_date','longitude','latitude','target']].copy()
    predictions['risk_score_uncalibrated'] = test_scores[selected.to_numpy()]
    predictions_path = output/'heldout-day-predictions.csv'
    predictions.to_csv(predictions_path,index=False)
    summary = {'source_doi':SOURCE_DOI,'source_url':manifest['source_url'],
               'subset_sha256':manifest['subset_sha256'],'subset_bytes':manifest['subset_bytes'],
               'bounds_wsen':manifest['bounds_wsen'],'requested_season':manifest['requested_season'],
               'trained_at_utc':datetime.now(timezone.utc).isoformat(),'sklearn_version':sklearn.__version__,
               'features':list(FEATURES),'target':'Cell in the final burned footprint of a fire assigned to the following start date; a FireCube regional hazard proxy, not next-day fire-front arrival',
               'native_feature_units':feature_units,
               'native_feature_ranges':{name:{'min':float(frame[name].min()),'max':float(frame[name].max())} for name in FEATURES},
               'split_years':{'train':[2017,2018,2019],'validation':[2020],'test':[2021]},
               'observations':{name:{'rows':len(data),'positive_cells':int(data.target.sum()),'positive_dates':int(data.loc[data.target==1,'target_date'].nunique()),
                                      'start':str(data.target_date.min().date()),'end':str(data.target_date.max().date())}
                               for name,data in splits.items()},
               'training_rows_after_negative_sampling':len(training),'negative_sampling_limit':60000,
               'decision_threshold':threshold,'threshold_selected_on':'2020 validation only',
               'metrics':metrics,'feature_importance':dict(zip(FEATURES,map(float,model.feature_importances_))),
               'evaluation_status':evaluation_status,'beats_average_precision_reference':bool(beat_reference),
               'guidance_ready':False,'applied_to_street_simulation':False,
               'model_path':str(model_path),'model_sha256':sha256_file(model_path),
               'heldout_day':str(prediction_date.date()),
               'heldout_predictions_sha256':sha256_file(predictions_path),
               'limitations':['Small geographic and seasonal convenience subset; not representative of all Greece or the US.',
                              'Few independent fire events and spatially correlated footprint pixels limit confidence; pixel counts are not independent fire-event counts.',
                              'Complete-case evaluation excludes missing features, including unavailable NDVI; missingness can bias the sampled population.',
                              'Satellite composite timing is inherited from FireCube; day alignment alone does not establish strict operational availability of all features.',
                              'Negative-sampled, class-weighted forest scores are uncalibrated, not real-world probabilities.',
                              'Source avg_rh metadata says percent, but observed values use a 0–1-like scale; native values are preserved without inventing a conversion.',
                              'Daily regional risk is separate from synthetic CA spread, route geometry, crew movement and property values.',
                              'No house-scale prediction, response-time validation or verified emergency-routing claims.']}
    temporary_summary = output/'summary.partial.json'
    temporary_summary.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    temporary_summary.replace(output/'summary.json')
    test = metrics['test']
    report = f'''# FireCube baseline — measured results

Source: [FireCube 1.0](https://zenodo.org/records/6475592), DOI {SOURCE_DOI}.
The derived subset uses original observations and preserves source coordinates and dates.
Subset SHA-256: `{manifest['subset_sha256']}`.

The random forest uses temperature, relative humidity, wind components,
precipitation and NDVI at day t to score the FireCube burned-footprint hazard
label assigned to date t+1. The label marks the final footprint of fires starting
on that date; it does not say the entire footprint burns on that first day.
Target definition: [FireCube research paper](https://doi.org/10.1029/2022GL099368).
There are no fire-label features or random train/test splits. Training uses
2017–2019; validation uses 2020; the held-out test year is 2021. Only training
negatives are sampled; validation/test retain their observed prevalence.

Test observations: {test['rows']:,}; positive burned-footprint cells: {test['positive_cells']}.
Average precision: {test['average_precision']}; baseline prevalence: {test['prevalence']}.
ROC AUC: {test['roc_auc']}. At the validation-selected threshold,
precision: {test['precision']}; recall: {test['recall']}; F1: {test['f1']}.

Evaluation status: **{evaluation_status}**. The validation set contains only
{metrics['validation']['positive_cells']} positive footprint cells. The model is
not used for response guidance. Pixel counts also overstate the number of
independent events; the split/event-date counts are recorded in `summary.json`.

These are preliminary results for a limited subset, not validated operational
accuracy. These six-feature and negative-sampling choices are a simplified
baseline, not a replication of the paper's model or reported accuracy. The exported forest scores are uncalibrated. The synthetic street
simulation does not use these scores as property-level spread probabilities.

''' + '\n'.join('- '+item for item in summary['limitations']) + '\n'
    (output/'REPORT.md').write_text(report)
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset',type=Path,default=DEFAULT_SUBSET)
    parser.add_argument('--output',type=Path,default=Path('reports/firecube'))
    args = parser.parse_args()
    result = train_baseline(args.subset,args.output)
    print(json.dumps(result['metrics'],indent=2))

"""Temporal label alignment and provenance guardrails for the real-data pipeline."""
import json

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip('xarray')

from fireguard.data.firecube import FEATURES, SOURCE_DOI, sha256_file
from fireguard.data.firecube_model import next_day_rows, temporal_splits, sampled_training, verify_subset


def test_next_day_labels_never_cross_gaps_or_use_future_features():
    dates = np.array(['2019-07-01','2019-07-02','2020-07-01','2020-07-02'],dtype='datetime64[D]')
    weather = np.array([10,20,30,40],dtype='float32').reshape(4,1,1)
    data = {name:(('time','y','x'),weather.copy()) for name in FEATURES}
    data['burned_areas'] = (('time','y','x'),np.array([0,1,1,0],dtype='float32').reshape(4,1,1))
    cube = xr.Dataset(data,coords={'time':dates,'y':[38.0],'x':[23.0]})
    rows = next_day_rows(cube)
    assert len(rows)==2  # No June-to-July interpolation or year-gap pairing.
    assert rows['avg_t2m'].tolist()==[10,30]
    assert rows['target'].tolist()==[1,0]
    assert np.all((rows.target_date.to_numpy()-rows.feature_date.to_numpy()).astype('timedelta64[D]')==np.timedelta64(1,'D'))
    assert 'burned_areas' not in FEATURES and 'ignition_points' not in FEATURES
    splits = temporal_splits(rows)
    assert len(splits['train'])==1 and len(splits['validation'])==1 and splits['test'].empty


def test_only_training_negatives_are_sampled_and_positives_preserved():
    data = pd.DataFrame({'target':[1,1]+[0]*20,'row':list(range(22))})
    sampled = sampled_training(data,negative_limit=4)
    assert len(sampled)==6 and sampled.target.sum()==2
    assert len(data)==22 and data.target.sum()==2
    pd.testing.assert_frame_equal(sampled,sampled_training(data,negative_limit=4))


def test_subset_provenance_rejects_tampering_and_substituted_datasets(tmp_path):
    path = tmp_path/'subset.nc'
    path.write_bytes(b'fixture only')
    manifest = {'source_doi':SOURCE_DOI,'subset_sha256':sha256_file(path)}
    meta = path.with_suffix('.provenance.json')
    meta.write_text(json.dumps(manifest))
    assert verify_subset(path)==manifest
    path.write_bytes(b'changed data')
    with pytest.raises(ValueError,match='checksum'):
        verify_subset(path)
    manifest['source_doi']='different-dataset'
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='official'):
        verify_subset(path)


def test_range_client_refuses_full_file_responses(monkeypatch):
    from fireguard.data import firecube
    class Response:
        status = 200
        headers = {}
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self,*args): raise AssertionError('Must reject before reading a full-file response')
    monkeypatch.setattr(firecube,'urlopen',lambda *args,**kwargs:Response())
    with pytest.raises(ValueError,match='byte range'):
        firecube.fetch_range(0,16)


def test_cached_range_file_preserves_seek_and_does_not_download_again(monkeypatch,tmp_path):
    from fireguard.data import firecube
    data = b'0123456789abcdef'
    requests = []
    def fetch(start,end):
        requests.append((start,end))
        return data[start:end]
    monkeypatch.setattr(firecube,'SOURCE_BYTES',len(data))
    monkeypatch.setattr(firecube,'fetch_range',fetch)
    with firecube.CachedRangeFile(tmp_path,block_size=4) as source:
        source.seek(2)
        assert source.read(7)==b'2345678'
        source.seek(-3,2)
        assert source.read(10)==b'def'
        source.seek(2)
        assert source.read(7)==b'2345678'
        with pytest.raises(ValueError,match='Unbounded'):
            source.read()
    assert len(requests)==4
    with firecube.CachedRangeFile(tmp_path,block_size=4) as source:
        assert source.read(16)==data
    assert len(requests)==4

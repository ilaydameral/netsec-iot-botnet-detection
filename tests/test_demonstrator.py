import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.netsec.demonstrator import (ROOT,ArtifactError,SchemaError,checked_path,manifest,example_bytes,
                                    parse_csv,predict_frame)


@pytest.fixture
def sample():
    m=manifest();return m,parse_csv(example_bytes(m),m['schema']['features']).frame


def test_csv_permutation_is_reordered_and_labels_are_not_silently_dropped(sample):
    m,f=sample;raw=f[f.columns[::-1]].to_csv(index=False).encode();p=parse_csv(raw,m['schema']['features'])
    assert p.reordered and list(p.frame)==m['schema']['features']
    np.testing.assert_allclose(p.frame,f,rtol=1e-14,atol=1e-14)
    with pytest.raises(SchemaError,match='Beklenmeyen'):
        parse_csv(f.assign(binary_label=1).to_csv(index=False).encode(),m['schema']['features'])
    with pytest.raises(SchemaError,match='Eksik'):
        parse_csv(f.iloc[:,:-1].to_csv(index=False).encode(),m['schema']['features'])


@pytest.mark.parametrize('value',['NaN','inf','1e100','=1+1','<script>alert(1)</script>',''])
def test_bad_numbers_fail_before_model_execution(sample,value):
    m,f=sample;f=f.astype(object);f.iloc[0,0]=value
    with pytest.raises(SchemaError):parse_csv(f.to_csv(index=False).encode(),m['schema']['features'])


def test_duplicate_headers_malformed_rows_and_empty_files_are_rejected(sample):
    m,f=sample;cols=m['schema']['features'];bad=cols.copy();bad[-1]=bad[0]
    for raw in [(','.join(bad)+'\n').encode(),(','.join(cols)+'\n1,2\n').encode(),b'',','.join(cols).encode()]:
        with pytest.raises(SchemaError):parse_csv(raw,cols)


def test_model_and_input_change_predictions_have_frozen_provenance_and_match_saved_rows(sample):
    m,f=sample;provenance=json.loads((ROOT/'app/assets/example_provenance.json').read_text())
    ids=[r['row_id'] for r in provenance['records']]
    for name in ['rf','xgb']:
        out,receipt=predict_frame(f,name,m,input_sha256='test-input')
        r=json.loads((ROOT/m['models'][name]['metadata']).read_text());saved=pd.read_parquet(ROOT/r['predictions']).set_index('row_id').loc[ids]
        np.testing.assert_allclose(out.probability_botnet,saved.probability_botnet,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(out.prediction,saved.prediction)
        assert out.run_id.eq(r['run_id']).all() and receipt['training_devices']==list(range(2,10))
        assert out.schema_sha256.eq(m['schema']['sha256']).all() and receipt['input_sha256']=='test-input'


def test_prediction_includes_the_exact_half_probability_boundary(sample,monkeypatch):
    m,f=sample
    class BoundaryModel:
        n_features_in_=115;classes_=np.array([0,1])
        def predict_proba(self,x):
            p=np.array([.5,np.nextafter(.5,0)])
            return np.c_[1-p,p]
    monkeypatch.setattr('src.netsec.demonstrator.joblib.load',lambda _:BoundaryModel())
    out,_=predict_frame(f.head(2),'rf',m)
    assert out.prediction.tolist()==[1,0]


def test_changed_or_outside_artifact_is_rejected(tmp_path):
    p=tmp_path/'artifact';p.write_bytes(b'original');digest=hashlib.sha256(b'original').hexdigest()
    assert checked_path('artifact',digest,tmp_path)==p
    p.write_bytes(b'changed')
    with pytest.raises(ArtifactError):checked_path('artifact',digest,tmp_path)
    with pytest.raises(ArtifactError):checked_path('../outside',digest,tmp_path)


def test_csv_limits_apply_before_inference(sample):
    m,f=sample;header=','.join(m['schema']['features'])+'\n';row=','.join(['1']*115)+'\n'
    with pytest.raises(SchemaError,match='10,000'):parse_csv((header+row*10001).encode(),m['schema']['features'])
    with pytest.raises(SchemaError,match='20 MB'):parse_csv(b'0'*(20*1024*1024+1),m['schema']['features'])


def test_maximum_row_count_preserves_predictions_across_all_inference_batches(sample):
    m,f=sample
    # Repeated real rows exercise ten batches and the partial source cycle.
    large=pd.concat([f]*313,ignore_index=True).iloc[:10000]
    for key in ['rf','xgb']:
        small,_=predict_frame(f,key,m);out,receipt=predict_frame(large,key,m)
        expected=np.resize(small.probability_botnet.to_numpy(),10000)
        np.testing.assert_allclose(out.probability_botnet,expected,rtol=0,atol=1e-12)
        assert receipt['rows']==10000 and out.row_number.tolist()==list(range(1,10001))

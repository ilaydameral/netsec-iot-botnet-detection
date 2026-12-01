import numpy as np
import pandas as pd
import pytest
from src.netsec.sensitivity import score_batches, compare_shared


class FrozenModel:
    classes_ = np.array([0, 1])
    def fit(self, *_):
        raise AssertionError('Inference-only extension must never fit')
    def predict_proba(self, x):
        return np.column_stack([1-x[:,0],x[:,0]])


def test_chunking_preserves_original_predictors_order_and_excludes_metadata(tmp_path):
    path=tmp_path/'clean.parquet'
    pd.DataFrame({'feature':[.1,.5,.9,.2,.8],'row_id':['a','b','c','d','e']}).to_parquet(path,index=False)
    eligible=pd.DataFrame({'row_id':['a','c','e'],'binary_label':[0,1,1],'device_id':[1]*3})
    batches=list(score_batches(FrozenModel(),path,eligible,['feature'],batch_rows=2))
    np.testing.assert_array_equal(np.concatenate([b[1] for b in batches]),[.1,.9,.8])
    assert [b[0] for b in batches]==[0,1,2]
    with pytest.raises(ValueError,match='alignment'):
        list(score_batches(FrozenModel(),path,eligible.iloc[::-1],['feature'],2))


def test_shared_controlled_subset_probability_and_exact_threshold_labels():
    eligible=pd.DataFrame({'row_id':['a','b','c'],'binary_label':[0,1,1]})
    controlled=pd.DataFrame({'row_id':['c','b'],'binary_label':[1,1],
                             'probability_botnet':[.9,.5],'prediction':[1,1]})
    assert compare_shared(eligible,np.array([.1,.5,.9]),controlled)['predicted_label_mismatches']==0
    with pytest.raises(ValueError,match='predictions changed'):
        compare_shared(eligible,np.array([.1,.4999999999999,.9]),controlled)
    with pytest.raises(ValueError,match='subset'):
        compare_shared(eligible,np.array([.1,.5,.9]),controlled.assign(row_id=['missing','b']))

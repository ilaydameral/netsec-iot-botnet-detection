import numpy as np
import pandas as pd
from src.netsec.stable_features import source_sample,estimate,subsets,top_indices


def test_selector_is_unchanged_by_excluded_and_validation_data():
    meta=pd.DataFrame([{'device_id':d,'binary_label':y} for d in range(1,10) for y in [0,1] for _ in range(8)])
    x=np.random.default_rng(7).normal(size=(len(meta),4));devices=list(range(3,10))
    positions,a=estimate(x,meta,devices,cap=6)
    changed=x.copy();changed[meta.device_id.isin([1,2])]=1e10
    changed_meta=meta.copy();changed_meta.loc[changed_meta.device_id.isin([1,2]),'binary_label']=1
    positions2,b=estimate(changed,changed_meta,devices,cap=6)
    np.testing.assert_array_equal(positions,positions2)
    np.testing.assert_allclose(a,b,rtol=0,atol=0)
    assert set(meta.iloc[positions].device_id)==set(devices)
    assert meta.iloc[positions].groupby(['device_id','binary_label']).size().eq(6).all()


def test_equal_scores_have_original_order_ties_and_subsets_stay_original_features():
    np.testing.assert_array_equal(top_indices([1,1,1,0],2),[0,1])
    frame=pd.DataFrame({'utility':[1,.9,.8,.7],'stability':[1,0,.1,.2],'pooled_mi':[4,3,2,1]})
    result=subsets(frame,k=2)
    assert len(result)==7 and len(result['all115'])==4
    for key,indices in result.items():
        assert list(indices)==sorted(set(indices))
        assert len(indices)==(4 if key=='all115' else 2)
    assert not np.array_equal(result['utility_l0'],result['utility_l1'])

import numpy as np
import pytest
from src.netsec.consistency_guard import partition,additions


def test_guard_uses_actual_float32_precision_and_canonical_signed_zero():
    x=np.array([[1.,-0.],[1.+1e-9,0.]]);y=np.array([0,1])
    assert partition(x,y,'float64')[2]['minimum_errors']==0
    assert partition(x,y,'float32')[2]['minimum_errors']==1


def test_refinement_scan_matches_full_recomputation_and_breaks_score_ties_by_column():
    x=np.array([[0,0,0,0],[0,1,1,0],[1,2,0,1],[1,3,1,1]],dtype=float);y=np.array([0,1,0,1])
    selected,rows,before,after=additions(x,y,[0],[1,1,1,1])
    assert list(selected)==[0,1] and before['minimum_errors']==2 and after['minimum_errors']==0
    for r in rows:
        expected=partition(x[:,[0,r['feature_index']]],y)[2]['minimum_errors']
        assert r['minimum_errors_after_add']==expected


def test_guard_stops_when_one_addition_cannot_repair_without_inventing_a_fallback():
    with pytest.raises(ValueError,match='No single addition'):
        additions(np.zeros((4,3)),np.array([0,1,0,1]),[0],np.ones(3))


def test_guard_rejects_invalid_labels_and_nonfinite_features():
    with pytest.raises(ValueError,match='binary'):
        partition([[1],[2]],[0,2])
    with pytest.raises(ValueError,match='Finite'):
        partition([[1],[np.nan]],[0,1])

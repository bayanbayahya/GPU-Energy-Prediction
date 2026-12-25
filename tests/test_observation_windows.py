import numpy as np
from src.feature_extraction.window_features import build_table, BASE_FEATS
from src.evaluation.splits import splits
from tests.synthetic import jobs_dict, make_jobs

def test_four_window_targets():
    jobs=jobs_dict(make_jobs())
    D={w:build_table(jobs,w,min_minutes=30,need_more_than_k=True) for w in [10,30,60,180]}
    ids=D[180].index
    assert len(ids)>0
    for w in D:
        t=D[w].loc[ids]
        assert np.allclose(t.e_first_true+t.e_rem,D[180].e_total)
        c=D[10].loc[ids].copy(); c['e_rem']=t.e_rem; c['rem_minutes']=t.rem_minutes
        assert np.allclose(c.e_rem,t.e_rem)
        assert np.allclose(c[BASE_FEATS],D[10].loc[ids,BASE_FEATS],equal_nan=True)

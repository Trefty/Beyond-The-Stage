import numpy as np
import pandas as pd
import pytest
from src.model import softmax, normalize, evaluate

def test_softmax():
    scores=softmax([1000,1001,1002])
    assert np.isclose(scores.sum(),1)
    assert np.all(np.diff(scores)>0)
    with pytest.raises(ValueError): softmax([1,2],0)

def test_normalize():
    assert normalize(pd.DataFrame({' Country ':[' The Netherlands ']})).country.iloc[0]=='netherlands'

def test_evaluation():
    a=pd.DataFrame({'country':['a','b'],'rank':[1,2]})
    b=pd.DataFrame({'country':['a','b'],'rank_real':[2,1]})
    r=evaluate(a,b)
    assert r['mae_rank']==1 and np.isclose(r['spearman'],-1)

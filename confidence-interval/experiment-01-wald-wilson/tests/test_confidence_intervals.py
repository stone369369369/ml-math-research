import numpy as np
from src.intervals import intervals
from src.exact_coverage import evaluate

def test_zero_count():
    bounds=intervals(0,10)
    assert bounds["Wald"]==(0,0)
    assert np.isclose(bounds["Wilson"][0],0)
    assert np.isclose(bounds["Wilson"][1],.2775328)

def test_exact_boundary():
    result=list(evaluate(10,.02,np.array([0,1])))
    assert np.isclose(result[0][1],.18289669)
    assert np.isclose(result[1][1],.98382236)

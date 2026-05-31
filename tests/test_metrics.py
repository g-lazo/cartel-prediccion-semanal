import numpy as np
from demanda.models.metrics import mae, rmse, wape


def test_metrics_known_values():
    y = np.array([10, 0, 5, 5])
    yhat = np.array([8, 0, 6, 7])
    assert mae(y, yhat) == 1.25                       # (2+0+1+2)/4
    assert round(rmse(y, yhat), 4) == round(np.sqrt((4+0+1+4)/4), 4)
    assert round(wape(y, yhat), 2) == 25.0            # 5/20*100

# Select ensemble weights on new series

A model trained on one set of stores may give the wrong weight to a seasonal
baseline when applied to a new store. Use `adapt_predictor` to run the original
candidates on the new panel and select a blend from released observations.
Global model parameters stay frozen. Local baselines read the new history at
each origin. The source predictor stays available for its original series.

```python
import pandas as pd

from falak_ml.forecast import Predictor, model
from falak_ml.forecast.predictor_adapt import adapt_predictor

stores = pd.DataFrame(
    {
        "unique_id": "old",
        "ds": pd.date_range("2024-01-01", periods=40),
        "y": [0, 5] * 20,
    }
)
source = Predictor(2, metric="mae").fit(
    stores,
    {"last": model("naive"), "cycle": model("seasonal", period=2)},
    windows=3,
)
new_store = stores.assign(
    unique_id="new",
    ds=pd.date_range("2024-02-01", periods=40),
    y=range(40),
)
adapted = adapt_predictor(source, new_store, windows=3)
assert source.weights["cycle"] == 1
assert adapted.weights["last"] == 1
print(adapted.validation_predictions())
print(adapted.predict())
adapted.save("new-store.zip")
restored = Predictor.load("new-store.zip")
pd.testing.assert_frame_equal(restored.predict(), adapted.predict())
```

Supply only new series with enough released history before the first validation
origin. Choose windows after the source training cutoff. The target needs the
same feature columns and frequency as the source. Models must support transfer.
Use `step` to set the spacing between origins and `ensemble_size` for the
number of greedy votes. Review the validation predictions as selection evidence.
Keep a later test period separate for measuring generalization.

The adapted predictor drops source calibration evidence because the blend and
series have changed. Source interval estimates do not carry over.

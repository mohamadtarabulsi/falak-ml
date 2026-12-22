# Update selected neural layers

When a new sales channel opens, you may want to update the output layer
using the latest sales and keep the learned recurrent weights intact. Inspect
`parameter_names` before choosing which parts of your fitted model to update.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(24)
history = pd.DataFrame(
    {
        "unique_id": "A",
        "ds": pd.date_range("2026-01-01", periods=24),
        "y": np.sin(days / 2) + days * 0.15,
    }
)
parent = forecast.neural(
    "lstm", context=6, block_size=2, hidden_size=4, epochs=1
).fit(history.head(18))
print(parent.parameter_names)

child = parent.fine_tune(
    history,
    epochs=2,
    new_only=True,
    parameters={"unfreeze": ["head.*"]},
)
print(child.predict(history, horizon=2))
```

The optimizer sees only the matching weights and biases. To update everything
except the head, use `parameters={"freeze": ["head.*"]}`. Choose one mode and
pass a nonempty list or tuple of case-sensitive shell patterns. Each pattern
must match at least one parameter, and some weights must remain trainable.
Names depend on the architecture and its settings.

`new_only=True` restricts training losses to targets released after the parent
cutoff. Earlier observations still supply context. Parameter selection leaves
the parent unchanged and applies only to this update. It does not switch
frozen layers to inference mode, disable dropout or freeze any running
statistics. To resume the same fine-tuning checkpoint, use the same parent and
select the same trainable parameters again. A later `fine_tune` call without
a selection trains all parameters, including after saving and reloading.

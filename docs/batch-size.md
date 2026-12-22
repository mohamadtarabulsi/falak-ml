# Choose a minibatch size for neural training

Try short training runs on the device and data you plan to use. Each size
gets a fresh network and optimizer. The largest size that completes the
requested updates with finite diagnostics becomes `suggested_size`.

From the repository root with [PyTorch installed](neural.md), run this
example to test several sizes and train a new model on the same windows.

```python
import dataclasses

from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "mlp",
    context=14,
    block_size=3,
    hidden_size=8,
    epochs=2,
    validation_windows=2,
)
windows = recipe.training_dataset(data)
result = forecast.batch_size_test(recipe, windows, steps=3)
print(result.training_windows, result.suggested_size)
print(result.trials.to_string(index=False))

if result.suggested_size is not None:
    chosen = dataclasses.replace(recipe, batch_size=result.suggested_size)
    fitted = chosen.fit_from_dataset(windows)
    print(fitted.predict(data, horizon=3))
```

On a CPU with one PyTorch thread, 138 training windows let the example
complete three optimizer updates at each size through 128. The first
trial included initialization. Timings will vary by device and workload.

| Batch size | Seconds | Batch bytes | Saved bytes |
| ---: | ---: | ---: | ---: |
| 8 | 3.8329 | 8,704 | 8,036 |
| 16 | 0.0096 | 17,408 | 15,300 |
| 32 | 0.0102 | 34,816 | 29,828 |
| 64 | 0.0100 | 69,632 | 58,884 |
| 128 | 0.0319 | 139,264 | 116,996 |

The test skipped size 256 because fewer windows were available. The
fresh fit with size 128 produced three forecasts for each of two series.

## Interpret the measurements

- `steps` counts optimizer updates. Each update consumes up to
  `accumulate_grad_batches` minibatches. The probe uses the recipe's initial
  learning rate, optimizer, clipping and batch cap. It replaces the epoch
  budget and scheduler and skips validation.
- `loss` measures the first training minibatch after the latest update,
  with dropout off. Different sizes evaluate different samples. Use
  held-out forecasts to compare accuracy.
- `seconds` includes setup, training and diagnostics. The first run can
  include expensive library initialization. Repeat the test after warmup
  for a local timing comparison.
- `batch_bytes` counts the logical size of one full minibatch of unscaled
  history, labels and feature tensors, excluding sample weights and dates
  skipped by an output shift.
- `saved_bytes` is the largest sum of tensor bytes saved by autograd over
  one update. It counts each save, including repeated views and tensors
  released between accumulated minibatches. Neither byte count measures
  peak memory. Parameters, optimizer state, device workspaces, validation
  and other processes may need additional memory.

The statuses are `ok`, `too_large` for sizes beyond the available windows,
`diverged` for a nonfinite loss or gradient norm, `out_of_memory` for a
recognized PyTorch allocation failure and `skipped` for larger eligible
sizes after that failure. Other exceptions propagate. A short test cannot
guarantee a full fit will succeed. Leave memory headroom, especially on
systems where the operating system can terminate a process before it
reports memory exhaustion. When no size succeeds, `suggested_size` is
`None`. Try smaller batches, such as `sizes=(1, 2, 4)`.

## Reuse the same windows

Passing raw history to `batch_size_test` calls
[`training_dataset`](neural-dataset.md) with the supplied frequency,
feature roles and sample weights. This checks input releases at every
simulated issue date and can exclude windows that ordinary unshifted
`fit` accepts at its training cutoff. Pass prepared windows to both
`batch_size_test` and the [learning rate sweep](learning-rate.md) to
reuse a custom selection and the same validation exclusions. Specify the
frequency and roles once, when preparing those windows. Keep later
evaluation periods outside the source history used for either diagnostic.

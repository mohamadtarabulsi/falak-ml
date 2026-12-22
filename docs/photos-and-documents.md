# Use photos, documents and long texts as inputs

The price of a used car depends on its photos as well as on its mileage. When a
column of your table names photos or documents, or holds long texts,
[`TablePredictor`](tables.md) reads them next to your numbers and categories. It
leaves them out if they don't improve predictions for rows it hasn't seen.

| Install | To read |
| --- | --- |
| `python -m pip install "falak-ml[tables]"` | The words of texts and of `.txt`, `.md` and `.docx` files |
| `python -m pip install "falak-ml[images]"` | Photos. Includes PyTorch |
| `python -m pip install "falak-ml[documents]"` | PDF files, and the meaning of words. Without PyTorch |
| `python -m pip install "falak-ml[sentences]"` | The same with models that read whole sentences. Includes PyTorch |

This example draws 150 crates of fruit. Their price rises with their weight,
which is in the table, and with the ripeness, which only the photo shows.

```python
import pathlib

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from falak_ml import tables

rng = np.random.default_rng(0)
folder = pathlib.Path("crates")
folder.mkdir()
rows = []
for number in range(150):
    ripe, weight = rng.uniform(), rng.uniform(5, 15)
    photo = Image.new("RGB", (200, 150), "tan")
    pen = ImageDraw.Draw(photo)
    for x, y in rng.uniform((0, 0), (170, 120), (25, 2)):
        color = (int(60 + 180 * ripe), int(180 - 140 * ripe), 40)
        pen.ellipse((x, y, x + 30, y + 30), fill=color, outline="black")
    photo.save(folder / f"{number}.jpg")
    price = weight * (1 + 2 * ripe) + rng.normal(0, 1)
    rows.append({"photo": f"{number}.jpg", "weight": weight, "price": price})
crates = pd.DataFrame(rows)

settings = tables.MediaSettings(images="mobilenet-small", folder=folder)
predictor = tables.TablePredictor("price", media=settings)
predictor.fit(crates, preset="fast")
print(predictor.report())
```

```text
Predicts price as a number.
The best choice, ensemble, beats always guessing the average: RMSE 2.805 against 8.575.
Scores come from 150 rows no model was trained on.

What was noticed about the columns:
- photo (image): read by mobilenet-small, helps (RMSE 5.992 without it, 2.879 with it)
```

The report compares the error without and with the photos. To predict, pass a
table with the same columns. New photos are read in the same way.

```python
print(predictor.predict(crates.head(2)).round().tolist())
```

```text
[17.0, 12.0]
```

From the command line, `falak-ml table cars.csv --target price --new new.csv`
does the same and writes the report, the scores and the predictions to a folder.

## What a cell can hold

- **Names.** `front.jpg; back.jpg` names two photos, whose results are averaged.
  Names are looked up in `folder`, next to the table's own file and in the
  current folder.
- **Contents.** Bytes, Pillow images, NumPy arrays of whole numbers up to 255,
  and the `{"bytes": ..., "path": ...}` cells of Hugging Face datasets.
- **Tables from other people.** A table can name any file on your computer. Pass
  `MediaSettings(only_in=["photos"])` to open files in these folders only, and
  none over 50 MB.
- **Web addresses.** They are only opened with `MediaSettings(allow_urls=True)`.
  Turn that on for tables you trust.

Columns are recognized by their file endings, and texts by having at least four
words on average. `TablePredictor(roles={"notes": "text"})` settles a doubtful
one, with `image`, `document`, `text` or `ignored`.

## Choose a model

Pretrained models turn a photo or a passage into numbers. Their weights are
downloaded from Hugging Face once. Your files stay on your computer.

| Name | Reads | Download | Time for 1,000 on four cores | Languages |
| --- | --- | --- | --- | --- |
| `mobilenet-small` | Photos | 15 MB | 11 s | |
| `dinov2-small` | Photos | 88 MB | 56 s | |
| `siglip2-base` (default) | Photos | 372 MB | 126 s | |
| `potion-small` (default) | Texts | 30 MB | 0.2 s | English |
| `potion-multilingual` | Texts | 512 MB | 0.8 s | 101 |
| `bge-small` | Texts | 133 MB | 66 s | English |
| `e5-multilingual` | Texts | 471 MB | 64 s | 94 |
| `qwen3` | Texts | 1.2 GB | 36 min | Over 100 |

All allow commercial use, under the MIT or Apache 2.0 license.
`tables.media_models()` lists their sources. Choose with
`MediaSettings(images="dinov2-small", text="bge-small")`. Another model on
Hugging Face works by its full name, such as `"timm/resnet18.a1_in1k"`, and so
does your own function. `None` uses the words of texts, or the size and the
colors of photos.

We measured the error on rows that no model was trained on, with
`preset="fast"`. Lower is better.

| Data | Predicts | Without the column | Words, or size and colors | Quick model | Slower model |
| --- | --- | --- | --- | --- | --- |
| [600 skin photos](https://huggingface.co/datasets/SalmaneExploring/pad-ufes-20) with patient data | Diagnosis, log loss | 0.793 | 0.793 | 0.720 | 0.590 `siglip2-base` |
| [700 photos of meals](https://github.com/google-research-datasets/nutrition5k) | Calories, RMSE | 176 | 157 | 127 | 109 `siglip2-base` |
| [3,000 clothing reviews](https://huggingface.co/datasets/chibifire/kaggle-womens-ecom-clothing-reviews) | Stars, log loss | 1.253 | 0.932 | 0.894 | 0.749 `bge-small` |
| [1,376 court opinions](https://huggingface.co/datasets/coastalcph/lex_glue) | Area of law, log loss | 2.095 | 0.686 | 0.673 | Not run |
| [1,732 job ads](https://huggingface.co/datasets/gplsi/fake_job_postings_balanced_en) | Fake or not, log loss | 0.588 | 0.545 | 0.547 | 0.548 `bge-small` |

A pretrained model added nothing to the words of the job ads and little to those
of the court opinions. Try `text=None` too. The quick models are
`mobilenet-small` and `potion-small`.

## What to watch out for

- **Copies.** The same photo or text in several rows makes scores look too good.
  Exact and close copies stay on one side of each test, with a warning. In the
  job ads, leaving them mixed would have cut the log loss from 0.54 to 0.13.
  Photos cropped by a few percent aren't recognized as copies.
- **Photos taken afterwards.** A photo of the repaired car gives the repair bill
  away. No check can see that, so ask when each file was made.
- **Unreadable files** count as missing. A warning names the first ones and
  `predictor.unread_files()` lists all with the reason.
- **Long documents** are read in passages of about 200 words. Models read up to
  16 of them, spread from start to end, and words are counted in all.
  `most_passages` changes that.
- **Scanned pages** need `python -m pip install docling onnxruntime` and
  `MediaSettings(scans=True)`. A page takes a few seconds.
- **Time.** An estimate is printed when more than a minute is left.
  `MediaSettings(cache="folder")` keeps the numbers of slow models, so that a
  second run skips them.
- **Saving.** `save` keeps the name and version of the pretrained model, not its
  weights. The computer that opens the file needs the same extra.
- The pretrained models themselves aren't adjusted to your photos or texts.

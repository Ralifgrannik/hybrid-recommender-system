# Data

`sample/` contains a small synthetic catalogue for a zero-download smoke test.
It does not contain MovieLens records.

Download the official MovieLens latest-small dataset with:

```bash
python -m scripts.download_movielens
```

The command creates `data/ml-latest-small/`. The downloaded dataset is excluded
from Git and remains subject to the GroupLens terms included in its archive.


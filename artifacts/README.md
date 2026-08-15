# Model artifacts

Generated recommender artifacts are intentionally excluded from Git.

Create a lightweight demo artifact:

```bash
python -m training.train \
  --data-dir data/sample \
  --artifact-path artifacts/recommender.joblib
```

For a portfolio release, attach the generated artifact to a versioned GitHub
Release together with the metrics JSON and SHA-256 checksum.


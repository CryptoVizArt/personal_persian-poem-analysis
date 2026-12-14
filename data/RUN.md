# Run acquisition
From repository root, with Python 3.10+ and internet:
```sh
git ls-remote https://github.com/ganjoor/ganjoor-data.git refs/heads/main
python -m unittest discover -s tests
python -m src.acquire --revision FULL_SHA --limit 3
python -m src.acquire --revision FULL_SHA
```
Replace FULL_SHA with the first column from git ls-remote. Default roots: Attar Mokhtarnameh, Hafez and Khayyam. For all Attar works pass --roots /attar /hafez /khayyam (includes disputed and non-poetic material; inspect exclusions). Outputs are local JSONL and manifest. A successful run must be checked for completeness against independent counts and schema. No extraction run verified yet.

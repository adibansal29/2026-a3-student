# Data

MSLR-WEB10K Fold1 (Qin & Liu, 2013). Line format: `label qid:N 1:v1 2:v2 ... 136:v136` (labels 0-4, features 1-based). No document ids -- the harness uses `"<qid>:<row>"`.

| split | MSLR file | location | labels |
|---|---|---|---|
| TRAIN | `train.txt` | `data/train/` | released |
| DEV | `vali.txt` | `data/dev/` | released; public leaderboard |
| HELD-OUT | `test.txt` | withheld | **never obtain or consult** (honor code) |

Get only Fold1 TRAIN/DEV with the selective utility below. If you already have a
permitted Fold1 directory containing these released files, use
`python scripts/prepare_mslr.py --fold-dir <.../Fold1>` instead. For fast iteration
use `data/toy/` (synthetic).

## Selective TRAIN/DEV retrieval

The student utility `scripts/fetch_mslr.py` retrieves only `Fold1/train.txt` and
`Fold1/vali.txt`, directly into the expected TRAIN/DEV directories. It uses HTTP
byte ranges, never downloads the complete archive, and refuses a server response
that ignores the requested range. No other fold or test payload is fetched.

```bash
python scripts/fetch_mslr.py --out data --manifest runs/mslr-download.json
```

The [official Microsoft release page](https://www.microsoft.com/en-us/research/project/mslr/)
links to OneDrive, which returned HTTP 403/connection resets from this network on
17 October 2026. The utility instead uses the public archive at
`https://storage.googleapis.com/personalization-takehome/MSLR-WEB10K.zip`.
Google Storage's stored MD5 metadata is required to match Microsoft's published
`97c5d4e7c171e475c91d7031e4fd8e79`; each request is pinned to the same ETag.
This checks server-stored archive metadata, not an independently computed hash of
the entire ZIP (which is deliberately not downloaded).

The ZIP CRC is checked while extracting each allowed file, and the manifest records
its SHA-256, size, CRC, source URL, revision, and exact downloaded byte ranges.
Complete files are promoted atomically. Rerunning reuses matching files; unexpected
existing data is never overwritten. Actual data remains ignored by Git and must
be excluded from the final submission ZIP.

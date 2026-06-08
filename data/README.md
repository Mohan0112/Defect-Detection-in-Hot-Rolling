# Data

The competition dataset is **not redistributed** in this repository.

To reproduce the pipeline, place the following files here:

```
data/
├── train.csv   # 1,352 rows × 51 cols  (CoilID, X1..X49, Y)
└── test.csv    # 339 rows × 50 cols    (CoilID, X1..X49)
```

These come from the Tata Steel × HackerEarth "Defect Detection in Hot Rolling"
challenge. `src/pipeline.py` reads `train.csv` / `test.csv` from its working
directory by default — adjust the paths at the top of the script if you keep
the data in `data/`.

## Schema

| Column | Description |
|---|---|
| `CoilID` | Unique coil identifier |
| `X1`–`X49` | Anonymized manufacturing sensor measurements |
| `Y` | Target: 1 = Alpha defect, 0 = no defect (train only) |

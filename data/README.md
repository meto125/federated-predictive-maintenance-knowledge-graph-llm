# Data

Raw datasets are not committed. Fetch them with:

```bash
./scripts/download_data.sh
```

Expected layout (verified against `CHECKSUMS.sha256`):

```text
data/
  CMAPSSData/                              # NASA C-MAPSS: train/test/RUL_FD00{1..4}.txt
  Microsoft Azure Predictive Maintenance/  # PdM_{telemetry,errors,maint,failures,machines}.csv
```

Sources:

- NASA C-MAPSS: https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data
- Microsoft Azure Predictive Maintenance: https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance

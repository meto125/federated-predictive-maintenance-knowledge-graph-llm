#!/usr/bin/env bash
# Download the two public datasets into data/ and verify them against data/CHECKSUMS.sha256.
#
#   NASA C-MAPSS  : public, fetched directly from data.nasa.gov.
#   Azure PdM     : hosted on Kaggle, needs the Kaggle CLI and an API token
#                   (https://www.kaggle.com/docs/api). Without them, download the
#                   zip manually from the URL below and unzip it into
#                   "data/Microsoft Azure Predictive Maintenance/".
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
CMAPSS_URL="https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
AZURE_SLUG="arnabbiswas1/microsoft-azure-predictive-maintenance"
AZURE_DIR="$DATA/Microsoft Azure Predictive Maintenance"

mkdir -p "$DATA"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ ! -f "$DATA/CMAPSSData/train_FD001.txt" ]; then
  echo "Downloading C-MAPSS ..."
  curl -fL --retry 3 -o "$TMP/cmapss.zip" "$CMAPSS_URL"
  mkdir -p "$DATA/CMAPSSData"
  unzip -q -o "$TMP/cmapss.zip" -d "$TMP/cmapss"
  find "$TMP/cmapss" -type f \( -name '*.txt' -o -name '*.pdf' \) -exec cp {} "$DATA/CMAPSSData/" \;
else
  echo "C-MAPSS already present."
fi

if [ ! -f "$AZURE_DIR/PdM_telemetry.csv" ]; then
  if command -v kaggle >/dev/null 2>&1; then
    echo "Downloading Azure PdM via Kaggle CLI ..."
    kaggle datasets download -d "$AZURE_SLUG" -p "$TMP" --unzip
    mkdir -p "$AZURE_DIR"
    find "$TMP" -maxdepth 2 -name 'PdM_*.csv' -exec cp {} "$AZURE_DIR/" \;
  else
    echo "Kaggle CLI not found. Download https://www.kaggle.com/datasets/$AZURE_SLUG"
    echo "and unzip the PdM_*.csv files into: $AZURE_DIR"
  fi
else
  echo "Azure PdM already present."
fi

echo "Verifying checksums ..."
(cd "$DATA" && shasum -a 256 -c --ignore-missing CHECKSUMS.sha256)
if [ ! -f "$AZURE_DIR/PdM_telemetry.csv" ]; then
  echo "C-MAPSS is ready; Azure PdM is still missing (see the instructions above)." >&2
  exit 1
fi
echo "All datasets present and verified."

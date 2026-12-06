#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
absolute() {
  python3 -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$1"
}
export MSC_DATA_DIR="$(absolute "${MSC_DATA_DIR:-${DATA_DIR:-$root/data}}")"
export MSC_RESULTS_DIR="$(absolute "${MSC_RESULTS_DIR:-${RESULTS_DIR:-$root/results}}")"
export MSC_FIG_DIR="$(absolute "${MSC_FIG_DIR:-${FIG_DIR:-$root/figures}}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$root"
mode="${1:-all}"
case "$mode" in
  all|check-data|rmd|test) ;;
  *) echo "Usage: $0 [all|check-data|rmd|test]" >&2; exit 2 ;;
esac
if [[ "$mode" == all || "$mode" == check-data ]]; then
  python3 -B scripts/00_download_public_data.py --check-only
fi
if [[ "$mode" == all || "$mode" == rmd ]]; then
  Rscript --no-save --no-restore scripts/render.R
fi
if [[ "$mode" == all || "$mode" == test ]]; then
  python3 -B -m pytest -v -p no:cacheprovider tests
fi


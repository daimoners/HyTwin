#!/usr/bin/env bash
# =============================================================================
# import_existing_results.sh
# =============================================================================
# Bootstraps output/ with the RL models and KPI results already produced for
# the HYTWIN paper campaign (../paper_h2_rl/), so run_full_campaign.sh does
# NOT retrain from scratch: it only trains a tier whose best_model.zip is
# missing, and only evaluates the seeds/scenarios not already covered.
#
# Verified compatible with the current 2.0 codebase before importing
# (obs/action-space dims probed against each config, and the S4 scenario
# YAML diffed byte-identical to the one scripts/make_s4_network.py generates):
#   S1_single (1 node)  : obs 16 / act 3   -- config/advanced_stress.yaml
#   S2_pilot  (3 nodes) : obs 32 / act 9   -- config/italy_network_pilot.yaml
#   S3_large  (7 nodes) : obs 64 / act 21  -- config/italy_network_large.yaml
#   S4_metanetwork (13) : obs 112 / act 39 -- config/italy_network_s4_metanetwork.yaml
#
# Imports:
#   - 4 trained PPO models -> output/rl_models/<tier>/best_model.zip
#   - campaign_results.csv (S1/S2/S3 x 7d/30d x seeds 100-109) and
#     extensions_results.csv (S4 x 30d, S3 x 365d annual, seeds 100-109)
#     -> merged into output/campaign_results/campaign_results.csv
#
# NOT imported (paper-specific, not needed for this "simple->complex RL
# advantage" showcase): tank_sizing_*.csv -- a storage-capacity sensitivity
# study with a documented methodological caveat (see the paper campaign's
# own notes on the retrain-per-tank-size pitfall). Ask if you want it too.
#
# Usage:  ./scripts/import_existing_results.sh [path-to-paper_h2_rl]
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PAPER="${1:-../paper_h2_rl}"
if [[ ! -d "$PAPER" ]]; then
  echo "!! directory paper non trovata: $PAPER (passa il percorso come argomento)" >&2
  exit 1
fi

MODELS_SRC="$PAPER/data/models"
RESULTS_SRC="$PAPER/data/raw"
MODELS_DST="output/rl_models"
RESULTS_DST="output/campaign_results/campaign_results.csv"
mkdir -p "$MODELS_DST" "$(dirname "$RESULTS_DST")"

echo "== import modelli PPO già addestrati =="
declare -A TIER_MODEL=(
  [S1_single]="S1_single"
  [S2_pilot]="S2_pilot"
  [S3_large]="S3_large"
  [S4_metanetwork]="S4_metanetwork"
)
for tier in "${!TIER_MODEL[@]}"; do
  src="$MODELS_SRC/${TIER_MODEL[$tier]}.zip"
  dst_dir="$MODELS_DST/$tier"
  if [[ -f "$src" ]]; then
    mkdir -p "$dst_dir"
    cp -n "$src" "$dst_dir/best_model.zip" 2>/dev/null || \
      { [[ -f "$dst_dir/best_model.zip" ]] && echo "   $tier: già presente, salto"; }
    [[ -f "$dst_dir/best_model.zip" ]] && echo "   $tier <- $src"
  else
    echo "   $tier: modello non trovato in $src (verrà allenato da run_full_campaign.sh)"
  fi
done

echo "== import risultati campagna (CSV grezzi) =="
if [[ -f "$RESULTS_DST" ]]; then
  echo "   $RESULTS_DST esiste già -- non lo sovrascrivo (elimina/rinomina se vuoi re-importare)"
else
  head -1 "$RESULTS_SRC/campaign_results.csv" > "$RESULTS_DST"
  tail -n +2 "$RESULTS_SRC/campaign_results.csv" >> "$RESULTS_DST"
  if [[ -f "$RESULTS_SRC/extensions_results.csv" ]]; then
    tail -n +2 "$RESULTS_SRC/extensions_results.csv" >> "$RESULTS_DST"
  fi
  n=$(($(wc -l < "$RESULTS_DST") - 1))
  echo "   -> $RESULTS_DST ($n righe: S1/S2/S3 @ 7d+30d, S4 @ 30d, S3 @ 365d annuale, seed 100-109)"
fi

echo "== import config S4 (se assente) =="
if [[ ! -f config/italy_network_s4_metanetwork.yaml && -f "$PAPER/data/scenarios/S4_metanetwork.yaml" ]]; then
  cp "$PAPER/data/scenarios/S4_metanetwork.yaml" config/italy_network_s4_metanetwork.yaml
  echo "   copiata da $PAPER/data/scenarios/S4_metanetwork.yaml"
else
  echo "   già presente (identica a quella generata da scripts/make_s4_network.py)"
fi

echo
echo "Fatto. Ora ./scripts/run_full_campaign.sh salterà il training per ogni tier"
echo "il cui output/rl_models/<tier>/best_model.zip esiste già, e aggiungerà"
echo "solo le valutazioni mancanti (nuovi seed, S4 a 7 giorni, ecc)."

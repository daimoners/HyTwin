#!/usr/bin/env bash
# =============================================================================
# run_full_campaign.sh
# =============================================================================
# End-to-end RL-vs-classical campaign across 4 complexity tiers (semplice ->
# complesso): S1_single (1 nodo) -> S2_pilot (3 nodi) -> S3_large (7 nodi) ->
# S4_metanetwork (13 nodi). Tier names match the ones already used in
# ../paper_h2_rl/data/{models,raw}/ on purpose, so:
#
#   - if you ran scripts/import_existing_results.sh first, an already-trained
#     tier is SKIPPED (no wasted retraining) and evaluation only ADDS new
#     seeds on top of the imported ones (default seeds 200+, disjoint from
#     the imported 100-109) -- same scenario names, so the CSV rows merge
#     into one coherent, higher-seed-count dataset;
#   - if you did NOT import anything, it trains + evaluates everything from
#     scratch exactly as before.
#
# For each tier:
#   1. trains one PPO policy (seed=0) with `python -m train` (skipped if
#      output/rl_models/<tier>/best_model.zip already exists; force with
#      FORCE_RETRAIN=1)
#   2. evaluates none / classical / rl on N_SEEDS held-out seeds, at both a
#      short (7-day) and a long (30-day) horizon, appending raw KPI rows to
#      output/campaign_results/campaign_results.csv
#
# This reuses hytwin.network.compare (the same reproducible harness used for
# the HYTWIN paper), so results are directly comparable to it. Output is RAW
# per-(scenario,seed,strategy) KPIs -- no plotting here, that happens later
# from the CSV.
#
# Usage
# -----
#   ./scripts/import_existing_results.sh            # optional but recommended:
#                                                     # reuse paper models/data first
#   ./scripts/run_full_campaign.sh                   # full run, defaults below
#   TIMESTEPS_SCALE=0.3 ./scripts/run_full_campaign.sh   # quicker smoke test
#   TIERS="S1_single S2_pilot" ./scripts/run_full_campaign.sh   # only cheap tiers
#   FORCE_RETRAIN=1 ./scripts/run_full_campaign.sh   # ignore imported models
#
# Meant to run for HOURS on a real machine (or MINUTES if models were
# imported and only evaluation is left) -- launch it under tmux/nohup:
#   tmux new -s campaign
#   ./scripts/run_full_campaign.sh 2>&1 | tee logs/full_campaign.log
#   (Ctrl-B D to detach, `tmux attach -t campaign` to check back in)
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# ---- knobs -------------------------------------------------------------
N_ENVS="${N_ENVS:-$(nproc)}"
N_SEEDS="${N_SEEDS:-10}"                 # eval seeds per tier: 200..200+N_SEEDS-1
TIMESTEPS_SCALE="${TIMESTEPS_SCALE:-1.0}"  # multiply all training budgets (e.g. 0.3 for a quick smoke test)
TIERS="${TIERS:-S1_single S2_pilot S3_large S4_metanetwork}"  # which tiers to run
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"      # 1 = retrain even if best_model.zip already exists (e.g. imported)
DT_SECONDS=600
STEPS_7D=1008     # 7 days @ 10-min steps
STEPS_30D=4320    # 30 days @ 10-min steps
OUT_CSV="output/campaign_results/campaign_results.csv"
MODELS_DIR="output/rl_models"
LOGS_DIR="logs"
mkdir -p "$MODELS_DIR" "$LOGS_DIR" "$(dirname "$OUT_CSV")"

echo "== HyTwin — campagna RL-vs-classico su $TIERS =="
echo "   n_envs=$N_ENVS  n_seeds_eval=$N_SEEDS  timesteps_scale=$TIMESTEPS_SCALE"
echo "   output CSV: $OUT_CSV"

# ---- per-tier definitions: name / config / n_steps / base_timesteps ----
# (timesteps/n_steps match exactly what produced the imported paper models,
# so a from-scratch retrain of any tier stays comparable to the imported one)
declare -A CONFIG=(
  [S1_single]="config/advanced_stress.yaml"
  [S2_pilot]="config/italy_network_pilot.yaml"
  [S3_large]="config/italy_network_large.yaml"
  [S4_metanetwork]="config/italy_network_s4_metanetwork.yaml"
)
declare -A TIMESTEPS=(
  [S1_single]=100000
  [S2_pilot]=150000
  [S3_large]=200000
  [S4_metanetwork]=350000
)
declare -A NSTEPS=(
  [S1_single]=288
  [S2_pilot]=432
  [S3_large]=576
  [S4_metanetwork]=768
)

# S4 config is generated (13-node meta-network, superset of S3) -- build it
# once if missing and it's in the requested tier list.
if [[ "$TIERS" == *S4_metanetwork* && ! -f "${CONFIG[S4_metanetwork]}" ]]; then
  echo "-- generazione config S4 (13 nodi) --"
  python scripts/make_s4_network.py
fi

EVAL_SEEDS="200-$((200 + N_SEEDS - 1))"

for TIER in $TIERS; do
  CFG="${CONFIG[$TIER]}"
  if [[ ! -f "$CFG" ]]; then
    echo "!! salto $TIER: config non trovata ($CFG)"
    continue
  fi
  BASE_TS="${TIMESTEPS[$TIER]}"
  TS=$(python3 -c "print(max(1000, int($BASE_TS * $TIMESTEPS_SCALE)))")
  NSTEPS_T="${NSTEPS[$TIER]}"
  MODEL_DIR="$MODELS_DIR/$TIER"
  MODEL_PATH="$MODEL_DIR/model"      # train_network_agent writes $MODEL_DIR/best_model.zip alongside it
  mkdir -p "$MODEL_DIR"

  echo
  echo "############################################################"
  echo "## $TIER  config=$CFG  timesteps=$TS  n_steps=$NSTEPS_T"
  echo "############################################################"

  # -- 1. training (seed 0, one policy per tier) --------------------------
  RL_MODEL="$MODEL_DIR/best_model"
  if [[ -f "${RL_MODEL}.zip" && "$FORCE_RETRAIN" != "1" ]]; then
    echo "-- $TIER: best_model.zip già presente (importato o da run precedente), salto il training --"
  else
    echo "-- training $TIER ($TS step, n_envs=$N_ENVS) --"
    python -m train \
      --config "$CFG" \
      --timesteps "$TS" \
      --n-envs "$N_ENVS" \
      --n-steps "$NSTEPS_T" \
      --seed 0 \
      --save "$MODEL_PATH" \
      2>&1 | tee "$LOGS_DIR/train_${TIER}.log"

    if [[ ! -f "${RL_MODEL}.zip" ]]; then
      echo "!! nessun best_model.zip per $TIER, uso il checkpoint finale"
      RL_MODEL="$MODEL_PATH"
    fi
  fi

  # -- 2. evaluation campaign: none/classical/rl[/mpc] x N_SEEDS x 2 orizzonti --
  MPC_FLAGS=()
  [[ "${INCLUDE_MPC:-1}" == "1" ]] && MPC_FLAGS=(--mpc --mpc-horizon-hours "${MPC_HORIZON_HOURS:-6.0}")

  echo "-- valutazione $TIER: 7 giorni x $N_SEEDS seed --"
  python scripts/run_campaign.py \
    --config "$CFG" --scenario-name "${TIER}_7d" \
    --steps "$STEPS_7D" --dt "$DT_SECONDS" --seeds "$EVAL_SEEDS" \
    --rl-model "$RL_MODEL" "${MPC_FLAGS[@]}" --out "$OUT_CSV" \
    2>&1 | tee "$LOGS_DIR/eval_${TIER}_7d.log"

  echo "-- valutazione $TIER: 30 giorni x $N_SEEDS seed --"
  python scripts/run_campaign.py \
    --config "$CFG" --scenario-name "${TIER}_30d" \
    --steps "$STEPS_30D" --dt "$DT_SECONDS" --seeds "$EVAL_SEEDS" \
    --rl-model "$RL_MODEL" "${MPC_FLAGS[@]}" --out "$OUT_CSV" \
    2>&1 | tee "$LOGS_DIR/eval_${TIER}_30d.log"

done

echo
echo "== campagna completata =="
echo "   risultati grezzi in: $OUT_CSV"
echo "   modelli addestrati in: $MODELS_DIR/<tier>/best_model.zip"
echo "   log per-tier in: $LOGS_DIR/"

#!/usr/bin/env bash
set -euo pipefail

stage=${1:?can or square}
can=data/robomimic/can_ph_v15
sq=data/robomimic/square_ph_v15
py=$can/venv/bin/python
export PYTHONPATH="$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4

run() { "$py" -u "experiments/$1.py" "${@:2}"; }
completed() {
  [[ -s $1 ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"]!="completed")' "$1"
}
wait_pair() {
  local failed=0
  wait "$1" || failed=1
  wait "$2" || failed=1
  return "$failed"
}

case "$stage" in
  can)
    base=$can/can_bar28_tail_compare_32k
    out=$base/fresh256_s57000
    target=$base/padded_matched_52500
    complete=$base/complete/checkpoints/step_032000
    padded=$base/padded/checkpoints/step_032000
    codec=$can/codec_can_s0_continue.gKCBCP
    [[ -s "$out/plan.json" ]]
    export LD_LIBRARY_PATH="$PWD/$can/glib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec 9>"$out/.queue.lock"
    flock -n 9

    can_rollout() {
      export MUJOCO_EGL_DEVICE_ID=0
      if ! completed "$3"; then
        run robomimic_can_bar_eval --device "cuda:$1" --run "$2" --seed-start 57000 --count 256 --out "$3"
      fi
    }
    can_rollout 0 "$complete" "$out/complete.json" >> "$out/complete.log" 2>&1 & first=$!
    can_rollout 1 "$padded" "$out/padded.json" >> "$out/padded.log" 2>&1 & second=$!
    wait_pair "$first" "$second"
    if [[ ! -s "$out/paired/paired.csv" ]]; then
      run robomimic_measurements analyze --plan "$out/plan.json" --arm "complete=$out/complete.json" \
        --arm "padded=$out/padded.json" --out "$out/paired"
    fi

    mkdir -p "$target"
    tree=$target/tree/checkpoints/step_016000
    k34=$target/k34
    bar=$target/bar/checkpoints/step_052500
    can_tree() {
      export MUJOCO_EGL_DEVICE_ID=0
      if ! completed "$tree/train.json"; then
        run robomimic_square_tree train --base-run "$padded" --reference "$padded/replay_dev32.json" \
          --mode parents_attn24 --seed 101 --steps 16000 --checkpoint-every 4000 --device cuda:0 --out "$target/tree"
      fi
      if ! completed "$k34/train.json"; then
        run robomimic_square_tree_exits train --source "$tree" --seed 101 --warm-updates 500 \
          --main-updates 4000 --device cuda:0 --out "$k34"
      fi
      if ! completed "$target/k26_fresh256.json"; then
        run robomimic_square_tree evaluate --run "$tree" --reference "$out/padded.json" \
          --count 256 --device cuda:0 --out "$target/k26_fresh256.json"
      fi
      run robomimic_square_tree_exits evaluate --run "$k34" --reference "$target/k26_fresh256.json" \
        --count 256 --device cuda:0 --out "$target/k34_fresh256"
    }
    can_bar() {
      export MUJOCO_EGL_DEVICE_ID=0
      if ! completed "$bar/train.json"; then
        # The continuation inherits padded windows from the pinned parent manifest.
        run robomimic_can_bar_train --task can --device cuda:1 --init-from-run "$padded" \
          --codec-run "$codec" --codec-replay "$codec/replay_valid.json" --vlm-snapshot "$can/a100_vlm" \
          --seed 303 --lr 3e-5 --accumulate 4 --steps 20500 --eval-every 2000 --checkpoint-every 4000 \
          --val-windows 160 --out "$target/bar"
      fi
      can_rollout 1 "$bar" "$target/bar_fresh256.json"
    }
    can_tree >> "$target/tree.log" 2>&1 & first=$!
    can_bar >> "$target/bar.log" 2>&1 & second=$!
    wait_pair "$first" "$second"
    if [[ ! -s "$target/paired/paired.csv" ]]; then
      run robomimic_measurements analyze --arm "bar32=$out/padded.json" --arm "bar525=$target/bar_fresh256.json" \
        --arm "k26=$target/k26_fresh256.json" --arm "tree8=$target/k34_fresh256/depth_08.json" \
        --arm "tree16=$target/k34_fresh256/depth_16.json" --arm "tree24=$target/k34_fresh256/depth_24.json" \
        --pair tree24:bar525 --pair tree16:bar525 --pair tree8:bar525 --pair k26:bar525 --out "$target/paired"
    fi ;;

  square)
    out=$sq/square_tail_compare_36k_s303
    temporal=$sq/square_temporal_confirm60000_matched
    parent=$sq/bar_square_continue_32k.48VERp/checkpoints/step_032000
    codec=$sq/codec_square_40000_s101.Jv8to9/diagnostic_step_035000
    trainer=$out/code/robomimic_can_bar_train.py
    reference=$can/bar_uniform_a100_300k.EF7wAq/preserved/step_008000/train.json
    exec 9>"$out/.queue.lock"
    flock -n 9
    square_bar() {
      local arm=$1 gpu=$2 prior=$3
      local dest=$out/$arm exact=$out/$arm/checkpoints/step_036000
      local tail_args=()
      if [[ $arm == padded ]]; then tail_args=(--include-tail-windows); fi
      echo "Waiting for Square coverage and the temporal worker on GPU $gpu"
      while ! completed "$out/coverage.json" || kill -0 "$(cat "$prior")" 2>/dev/null; do sleep 30; done
      export MUJOCO_EGL_DEVICE_ID=$gpu
      if ! completed "$exact/train.json"; then
        "$py" -u "$trainer" --task square --device "cuda:$gpu" --init-from-run "$parent" \
          --codec-run "$codec" --codec-replay "$codec/replay_valid.json" --min-codec-retained-successes 14 \
          --vlm-snapshot "$can/a100_vlm" --vlm-reference "$reference" --seed 303 --lr 3e-5 --accumulate 4 \
          --steps 4000 --eval-every 2000 --checkpoint-every 4000 --val-windows 160 \
          --checkpoint-sr-count 32 --sr-seed-start 60400 --out "$dest" "${tail_args[@]}"
      fi
    }
    square_bar complete 0 "$temporal/tree101.pid" >> "$out/complete.log" 2>&1 & first=$!
    square_bar padded 1 "$temporal/tree102.pid" >> "$out/padded.log" 2>&1 & second=$!
    wait_pair "$first" "$second"
    complete=$out/complete/checkpoints/step_036000
    padded=$out/padded/checkpoints/step_036000
    run robomimic_measurements analyze --arm "complete=$complete/replay_dev32.json" \
      --arm "padded=$padded/replay_dev32.json" --train "complete=$complete/train.json" \
      --train "padded=$padded/train.json" --pair padded:complete --out "$out/paired" ;;
  *) exit 2 ;;
esac

#!/usr/bin/env bash
# Round 3 (approved 2026-12-01). GPU 1 and CPU cores 0-11 only. Status in logs/chain.status.
# A failed step is logged and the queue moves on; check gates and CSVs, not exit codes alone.
cd /home/golobs/MIAsOnFineTunedSingleCell || exit 1
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10
PY="taskset -c 0-11 /home/golobs/miniconda3/condabin/conda run --no-capture-output -n scfm_ python"
step() {
    local name=$1; shift
    echo "$(date -u +%FT%TZ) start $name" >> logs/chain.status
    "$@" > "logs/$name.log" 2>&1
    echo "$(date -u +%FT%TZ) $name exit $?" >> logs/chain.status
}
step scgpt_tienoise $PY scripts/exp_scgpt_tienoise.py
step shadow_20 $PY scripts/exp_shadow_scale.py --nd 20
step olmo $PY scripts/exp_olmo.py
step shadow_50 $PY scripts/exp_shadow_scale.py --nd 50
step shadow_100_ok $PY scripts/exp_shadow_scale.py --nd 100 --datasets ok
step shadow_100_aida $PY scripts/exp_shadow_scale.py --nd 100 --datasets aida
step shadow_200_ok $PY scripts/exp_shadow_scale.py --nd 200 --datasets ok
echo "$(date -u +%FT%TZ) round 3 complete" >> logs/chain.status

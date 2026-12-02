#!/usr/bin/env bash
# Runs after round 3 so GPU 1 holds one job at a time.
cd /home/golobs/MIAsOnFineTunedSingleCell || exit 1
until grep -q "round 3 complete" logs/chain.status; do sleep 300; done
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=10 OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10
echo "$(date -u +%FT%TZ) start olmo_icl" >> logs/chain.status
taskset -c 0-11 /home/golobs/miniconda3/condabin/conda run --no-capture-output -n scfm_ python scripts/exp_olmo_icl.py > logs/olmo_icl.log 2>&1
echo "$(date -u +%FT%TZ) olmo_icl exit $?" >> logs/chain.status

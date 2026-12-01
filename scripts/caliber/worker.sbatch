#!/bin/bash
#SBATCH --job-name=cal-worker
#SBATCH --output=logs/slurm/worker-%j.out
#SBATCH --error=logs/slurm/worker-%j.out
#SBATCH --qos=long
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#
# GPU worker: repeatedly claims a task from the CALIBER queue and runs it.
# A task is claimed by atomically renaming pending/<name> -> running/<name>.<jobid>,
# so concurrent workers never run the same task. Tasks whose REQUIRES is not yet
# in done/ are skipped until it is. The worker exits when nothing is claimable
# for IDLE_EXIT_MIN minutes, or when too little wall time remains.
#
#   sbatch scripts/caliber/worker.sbatch          # start one worker (start a few)
#
# Env: QUEUE, ARTIFACT_DIR, DB_INFO, CONDA_ENV, IDLE_EXIT_MIN (default 20),
#      MIN_REMAINING_MIN (default 240: do not start a task with less time left).
set -uo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
QUEUE="${QUEUE:-/fs1/projects/benchmarking_PIDS/sherwin_dir/caliber_queue}"
ARTIFACT_DIR="${ARTIFACT_DIR:-/fs1/projects/benchmarking_PIDS/sherwin_dir/artifacts_v3/}"
DB_INFO="${DB_INFO:-/fs1/projects/benchmarking_PIDS/sherwin_dir/db_server.info}"
CONDA_ENV="${CONDA_ENV:-pids3}"
IDLE_EXIT_MIN="${IDLE_EXIT_MIN:-20}"
MIN_REMAINING_MIN="${MIN_REMAINING_MIN:-720}"
JOB="${SLURM_JOB_ID:-local$$}"

cd "${REPO_DIR}"
mkdir -p "${QUEUE}"/{pending,running,done,failed,logs}

set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export NLTK_DATA="${NLTK_DATA:-${HOME}/nltk_data}"
export CALIBER_PACK=1   # pack edge-loss CSVs after each member (file-count quota)
export CALIBER_SKIP_EDGE_SCORES=1   # do not write per-epoch edge-score pickles (block quota)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # fewer fragmentation OOMs (R-CAID FIVEDIRECTIONS)
# Per-batch edge-loss CSVs (up to ~130k files and ~8 GB per THEIA_E5 member) are written to
# node-local disk and only the packed Parquet reaches the fileset (1.024M file quota).
LOCAL_SCRATCH="${TMPDIR:-/tmp}/caliber_edges_${JOB}"
GPFS_SCRATCH="/fs1/projects/benchmarking_PIDS/sherwin_dir/caliber_scratch/${JOB}"
LOCAL_MIN_GB="${LOCAL_MIN_GB:-150}"   # node /tmp is shared with other users: use it only when roomy
# Datasets whose per-member edge CSVs outgrow a node's root disk (TRACE_E5 filled gpu3's 246 GB rootfs, which
# also holds the slurmd spool, and drained the node on 2026-12-01): always use the fileset scratch for them.
GPFS_ONLY_DATASETS="${GPFS_ONLY_DATASETS:-TRACE_E5}"
trap 'rm -rf "${LOCAL_SCRATCH}" "${GPFS_SCRATCH}"' EXIT TERM INT
# Do not start a task when the fileset is close to its file-count or block quota.
MAX_FILES_FRAC="${MAX_FILES_FRAC:-0.85}"
MAX_BLOCKS_FRAC="${MAX_BLOCKS_FRAC:-0.90}"
quota_ok() {
    local line
    line=$(/usr/lpp/mmfs/bin/mmlsquota -j benchmarking_PIDS fs1 2>/dev/null | awk '$2=="FILESET"')
    [[ -z "${line}" ]] && return 0
    # fields: fs FILESET blocks quota limit ... | files quota limit ...  (blocks in KB)
    awk -v f="${MAX_FILES_FRAC}" -v b="${MAX_BLOCKS_FRAC}" '{
        for (i = 1; i <= NF; i++) if ($i == "|") break;
        exit !(($(i+1) < f * $(i+2)) && ($3 < b * $4)) }' <<< "${line}"
}
python -c "import torch; print('worker', '${JOB}', 'on', '$(hostname)', 'cuda:', torch.cuda.is_available())"

START=$(date +%s)
LIMIT_MIN=$(squeue -h -j "${JOB}" -o %l 2>/dev/null | awk -F'[-:]' '{ if (NF==4) print $1*1440+$2*60+$3; else if (NF==3) print $1*60+$2; else print 2880 }')
LIMIT_MIN="${LIMIT_MIN:-2880}"

remaining_min() { echo $(( LIMIT_MIN - ( $(date +%s) - START ) / 60 )); }

claim() {  # prints claimed path or nothing
    local f name req
    for f in $(ls -1tr "${QUEUE}/pending" 2>/dev/null | grep -v '^\.'); do   # FIFO
        req=$(grep -m1 '^REQUIRES=' "${QUEUE}/pending/${f}" 2>/dev/null | cut -d= -f2-)
        if [[ -n "${req}" ]] && ! compgen -G "${QUEUE}/done/${req}*" >/dev/null; then
            continue
        fi
        if mv "${QUEUE}/pending/${f}" "${QUEUE}/running/${f}.${JOB}" 2>/dev/null; then
            echo "${QUEUE}/running/${f}.${JOB}"
            return
        fi
    done
}

idle_since=$(date +%s)
while true; do
    if (( $(remaining_min) < MIN_REMAINING_MIN )); then
        echo "[$(date)] less than ${MIN_REMAINING_MIN} min left; exiting"; break
    fi
    if ! quota_ok; then
        echo "[$(date)] fileset near quota (limits: files ${MAX_FILES_FRAC}, blocks ${MAX_BLOCKS_FRAC}; now: $(/usr/lpp/mmfs/bin/mmlsquota -j benchmarking_PIDS fs1 2>/dev/null | awk '$2=="FILESET"{for (i = 1; i <= NF; i++) if ($i == "|") break; printf "files %.2f, blocks %.2f", $(i+1)/$(i+2), $3/$4}')); waiting"
        idle_since=$(date +%s); sleep 300; continue
    fi
    task=$(claim)
    if [[ -z "${task}" ]]; then
        if (( ( $(date +%s) - idle_since ) / 60 >= IDLE_EXIT_MIN )); then
            echo "[$(date)] idle for ${IDLE_EXIT_MIN} min; exiting"; break
        fi
        sleep 60; continue
    fi
    idle_since=$(date +%s)

    name=$(basename "${task}" ".${JOB}")
    SYSTEM=$(grep -m1 '^SYSTEM=' "${task}" | cut -d= -f2-)
    DATASET=$(grep -m1 '^DATASET=' "${task}" | cut -d= -f2-)
    SEED=$(grep -m1 '^SEED=' "${task}" | cut -d= -f2-)
    ARGS=$(grep -m1 '^ARGS=' "${task}" | cut -d= -f2-)
    read -r DB_HOST DB_PORT _ < "${DB_INFO}"
    log="${QUEUE}/logs/${name}.log"
    free_gb=$(df --output=avail -BG "${TMPDIR:-/tmp}" | tail -1 | tr -dc 0-9)
    if [[ " ${GPFS_ONLY_DATASETS} " == *" ${DATASET} "* ]]; then export CALIBER_EDGE_SCRATCH="${GPFS_SCRATCH}"
    elif (( ${free_gb:-0} >= LOCAL_MIN_GB )); then export CALIBER_EDGE_SCRATCH="${LOCAL_SCRATCH}"
    else export CALIBER_EDGE_SCRATCH="${GPFS_SCRATCH}"; fi
    echo "[$(date)] START ${name} (log ${log}; scratch ${CALIBER_EDGE_SCRATCH}, node /tmp free ${free_gb}G)"

    # shellcheck disable=SC2086
    if python pidsmaker/main.py "${SYSTEM}" "${DATASET}" \
            --artifact_dir "${ARTIFACT_DIR}" \
            --database_host "${DB_HOST}" --database_port "${DB_PORT}" \
            --training.seed "${SEED}" ${ARGS} > "${log}" 2>&1 \
       && python -m caliber.pidsmaker_bridge manifest "${SYSTEM}" "${DATASET}" \
            --artifact_dir "${ARTIFACT_DIR}" --training.seed "${SEED}" ${ARGS} >> "${log}" 2>&1; then
        mv "${task}" "${QUEUE}/done/${name}"
        echo "[$(date)] DONE  ${name}"
    else
        # the run's CSVs on scratch are lost: make a retry retrain rather than re-evaluate
        python -m caliber.pidsmaker_bridge drop_unpacked "${SYSTEM}" "${DATASET}" \
            --artifact_dir "${ARTIFACT_DIR}" --training.seed "${SEED}" ${ARGS} >> "${log}" 2>&1
        mv "${task}" "${QUEUE}/failed/${name}"
        echo "[$(date)] FAIL  ${name} -> see ${log}"
    fi
    rm -rf "${CALIBER_EDGE_SCRATCH}"
done

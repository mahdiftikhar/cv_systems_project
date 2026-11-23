#!/usr/bin/env bash
# Experiment 12: autoregressive decoding, ViSpec and HiViS on LLaVA-1.6 Vicuna 7B in one allocation.
# Usage: [PROMPT_STYLE=long|short] [METHOD_ORDER="autoregressive vispec hivis"] bash experiment/12_llava_hivis/run.sh
# Each method gets its own run folder from run_method.sh, so every speedup compares run folders
# of one job. METHOD_ORDER must name each of the three methods exactly once; repeated jobs rotate
# it so that no method always runs first.
set -uo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 0 ]]; then
    echo "Usage: [METHOD_ORDER=\"autoregressive vispec hivis\"] $0" >&2
    exit 2
fi
export METHOD_ORDER="${METHOD_ORDER:-autoregressive vispec hivis}"
read -r -a methods <<< "$METHOD_ORDER"
if [[ "$(printf '%s\n' "${methods[@]}" | sort | tr '\n' ' ')" != "autoregressive hivis vispec " ]]; then
    echo "METHOD_ORDER must hold autoregressive, vispec and hivis once each, got '$METHOD_ORDER'" >&2
    exit 2
fi

failed=0
for method in "${methods[@]}"; do
    printf 'method_started_utc=%s method=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$method"
    bash "$experiment_dir/run_method.sh" "$method"
    rc=$?
    printf 'method_finished_utc=%s method=%s exit_code=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$method" "$rc"
    [[ $rc -eq 0 ]] || failed=1
done
exit "$failed"

#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 10 || $1 != RoboDojo || $4 != arx_x5 || $5 != ee ]]; then
    echo "Usage: eval.sh RoboDojo TASK MODEL arx_x5 ee SEED POLICY_GPU SIM_GPU POLICY_PYTHON SIM_ENV" >&2
    exit 2
fi
: "${PELICAN_ROOT:?Set the local release root}"
policy_dir=$(cd "$(dirname "$0")" && pwd)
xpl=$(cd "$policy_dir/../.." && pwd)
bench=$(dirname "$xpl")
utils=$xpl/utils
port=$(bash "$utils/get_free_port.sh")
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
policy_python=$9
if [[ -d $9 ]]; then policy_python=$9/bin/python; fi
CUDA_VISIBLE_DEVICES=$7 PYTHONPATH="$bench:${PYTHONPATH:-}" "$policy_python" "$xpl/setup_policy_server.py" \
    --config_path "$policy_dir/deploy.yml" --overrides port="$port" host=localhost \
    bench_name="$1" task_name="$2" ckpt_name="$3" env_cfg_type="$4" seed="$6" \
    policy_name=Unify action_type="$5" gpu_id="$7" &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
bash "$utils/wait_for_policy_server.sh" localhost "$port" "$server" "Pelican policy" 1200
bash "$utils/setup_env_client.sh" "$utils" "$policy_dir/deploy.yml" "${10}" "$port" \
    "$1" "$2" "$4" Unify "ckpt_name=$3,action_type=$5" "$bench" "$6" "$8" localhost

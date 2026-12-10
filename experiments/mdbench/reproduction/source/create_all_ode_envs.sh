#!/usr/bin/env bash
set -euo pipefail

# Do not pass shell proxy settings or user pip configuration to pip subprocesses.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PIP_PROXY
export NO_PROXY='*'
export no_proxy='*'
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1

create_if_missing() {
    local env_name="$1"
    local env_file="$2"
    if conda env list | awk '{print $1}' | grep -Fxq "$env_name"; then
        echo "Environment $env_name already exists; keeping it unchanged."
    else
        echo "Creating $env_name from $env_file"
        conda env create -f "$env_file"
    fi
}

create_if_missing dongming server_envs/dongming.yml
create_if_missing dongming-numpy2 server_envs/dongming-numpy2.yml
create_if_missing dongming-dso server_envs/dongming-dso.yml
create_if_missing dongming-odeformer server_envs/dongming-odeformer.yml
create_if_missing dongming-e2e server_envs/dongming-e2e.yml
create_if_missing mdbench-seek mdbench/algorithms/ode/seek/environment.yml

echo "All six environments are available."


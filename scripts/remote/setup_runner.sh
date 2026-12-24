#!/usr/bin/env bash
# Register a GitHub Actions runner for the PRIVATE trigger repo, in user space
# (no sudo, no system service). It makes outbound HTTPS connections to GitHub
# only; nothing listens on this machine.
#
#   scripts/remote/setup_runner.sh OWNER/PRIVATE_REPO
#
# Needs `gh` logged in with admin rights on that repo. Refuses public repos.
set -euo pipefail
repo="${1:?usage: setup_runner.sh OWNER/PRIVATE_REPO}"
vis=$(gh repo view "$repo" --json visibility -q .visibility)
[[ "$vis" == "PRIVATE" ]] || { echo "refusing: $repo is $vis, the runner must serve a private repo"; exit 1; }
dir="$HOME/actions-runner-dvv"
mkdir -p "$dir" && cd "$dir"
if [[ ! -x ./config.sh ]]; then
  ver=$(gh api repos/actions/runner/releases/latest -q .tag_name | sed 's/^v//')
  curl -fsSL -o runner.tgz "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz"
  tar xzf runner.tgz && rm runner.tgz
fi
token=$(gh api -X POST "repos/$repo/actions/runners/registration-token" -q .token)
./config.sh --unattended --replace --url "https://github.com/$repo" --token "$token" \
  --name "$(hostname)-dvv" --labels siletzia --work _work
unset token
setsid nohup ./run.sh > "$dir/runner.log" 2>&1 < /dev/null &
echo "runner started (log: $dir/runner.log). Restart after a reboot with:"
echo "  cd $dir && setsid nohup ./run.sh > runner.log 2>&1 < /dev/null &"

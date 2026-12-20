# Running dv/v evaluations while you are logged off

Evaluations run in a **queue on the GPU host**. You add a job, a worker
process on the host runs it, and nothing needs to stay connected: not your
laptop, your phone, nor the SSH or Claude session that added the job.

The queue keeps two lines (called lanes), each running one job at a time:

- **gpu**: open models on the evaluation GPU, one after another. It also waits
  for any dv/v run that was started by hand.
- **api**: hosted models billed per token (Claude). These need `--paid`.

Every job repeats each case 3 times by default, so each result comes with
run-to-run spread and repeat agreement. Results, summaries and the leaderboard
land in the run folder under `$REPERE_EVAL_DATA_DIR/runs/dvv-agent/`.

## One-time setup on the host

```bash
cd ~/repere
cp scripts/remote/host.env.example scripts/remote/host.env   # then edit the paths
source scripts/remote/host.env
pixi run -e rca dvv-queue start     # starts both workers; safe to repeat
```

The workers keep running after you log out. After a reboot, run `start` again.

## From a terminal (SSH from a phone app, or a remote Claude Code session)

```bash
cd ~/repere && source scripts/remote/host.env
pixi run -e rca dvv-queue add config/dvv/base_cases.yaml --models gemma4-e4b gemma4-12b
pixi run -e rca dvv-queue add config/dvv/base_cases.yaml --models claude-sonnet-5-5 --paid
pixi run -e rca dvv-queue status
pixi run -e rca dvv-queue cancel <job-id>      # pending jobs only
```

## From the GitHub phone app (optional)

This needs a **private** GitHub repository, used only as a remote control. Do
not use repere, which is public: a runner attached to a public repository would
run anyone's pull request on the GPU host.

1. Create a private repository (for example `dvv-control`) and add
   `scripts/remote/dvv-queue.yml` to it as `.github/workflows/dvv-queue.yml`.
2. On the host: `scripts/remote/setup_runner.sh OWNER/dvv-control`. This
   installs a GitHub runner in your home folder. It needs no administrator
   rights and opens no port: it only calls out to GitHub.
3. On the phone: GitHub app → the repository → Actions → "dv/v queue" →
   Run workflow. Choose `status`, `add` or `cancel`. The run's summary shows
   the queue.

The workflow only adds, cancels or lists jobs, and it finishes in seconds. The
evaluation itself runs in the queue on the host. No key is stored on GitHub:
the Anthropic key stays in `~/repere/.env.paid` on the host.

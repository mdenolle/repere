# Hidden phase picking pilot

This pilot extends [P3.3](https://github.com/mdenolle/repere/issues/13) to a pinned [AgentSeismo dataset](https://huggingface.co/datasets/AgentSeismo/vlm-phase-picking/blob/8b47135fcdb2e5db5e6cd80aa9fbe4c3bdf1a76e/README.md). It tests image-based P and S picks on shifted windows of known events. It cannot establish performance on unseen earthquakes or an end-to-end catalog.

## Paired evaluation

Use an isolated Python environment, the authorized SeisBench PNW archive and a local vision model served through Inspect. Respect the source dataset's noncommercial license. Set PNW_DATASET_DIR to the directory containing metadata.csv and waveforms.hdf5. Set MODEL to the configured Inspect model identifier. Run from the repository root.

```bash
python -m pip install -e '.[picking,test]'
umask 077
export REPERE_SECRET_SEED="$(python -c 'import secrets; print(secrets.randbits(256))')"
export INSPECT_LOG_DIR="$(mktemp -d)"
task=src/repere_suites/agentseismo/hidden_picking.py@hidden_picking
for control in true false; do
  inspect eval "$task" --model "$MODEL" -T control="$control" -T draw=round1 -T window_length_samples=2000
done
# Before unsetting the seed, supply the two private .eval paths in this order.
python -m repere_suites.agentseismo.paired_report "$CONTROL_LOG" "$HIDDEN_LOG" --draw round1
unset REPERE_SECRET_SEED
```

The report expects one complete run per condition. It verifies the replayed image hashes, matches scores by trace, and computes a percentile interval for the change in hit rate using 10,000 paired trace resamples. This interval addresses variation across traces in one draw. It does not capture variation across draws or model runs.

For replay, retain the seed privately before unsetting it. Use the same seed, draw, archive, software versions and window length across agents. Reuse an input only within its intended comparison. Check the images_sha256 value across agents for each condition. Rotate the seed for an independent evaluation. The task downloads pinned public benchmark data or uses the Hugging Face cache. Set HF_HUB_OFFLINE=1 for a fully cached run. Raw PNW waveforms must already be available locally.

Keep Inspect logs private. They include images and signed errors that can reveal answers. The no-tools solver receives an anonymous image and prompt. Never grant agents access to the evaluation host, its environment, the archive, earlier runs or reference catalogs. A shifted image can still be matched against known signals.

## Design and limitations

The shared prepare_comparison function loads a generator's parents once, draws one variant per eligible case and checks baseline parity in memory. This pilot does not register a disk exporter. The control renders the original public window with the same renderer as its variant. It differs from the published PNG and is a separate experimental condition.

* Select one length per run, in samples at 100 Hz (1000, 2000, 4000 or 6000). The four lengths share the same 100 traces. Group uncertainty estimates by source trace.
* Match event and station codes, check sample rate and verify both absolute arrivals against PNW within one sample. Shift the origin by 51–200 samples in either direction, retaining 50 samples of margin on both sides of the pair. Subtract that shift from both reference picks. No wrapping or padding is allowed.
* Reject invalid records and abort the comparison if either onset proxy changes by more than five percentage points. The P proxy uses vertical energy and the S proxy uses combined horizontal energy. Both compare adjacent half-second intervals. These proxies can miss changes in visual difficulty. Review the rendering and thresholds with a seismologist before ranking agents.
* Report the mean share within 0.5 s alongside P and S mean absolute error in milliseconds. Missing or invalid picks count as misses and are counted separately per phase. MAE is omitted when no pick is available. No automatic leaderboard promotion occurs.

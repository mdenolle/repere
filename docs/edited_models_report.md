# Editing the weights of a small model for RCA Atlas: audit and first evaluation

Technical report, 27 December 2026. Prepared with Claude Code (Claude Opus 5.6) for the Repère team, as a
basis for a publication. The edit is the work of Maleen Kidiwela; the audit and the evaluation are Repère's.

## Summary

RCA Atlas answers questions about the Regional Cabled Array from evidence it retrieves. To make a small
open model, Qwen3.5-4B, answer better, its weights were changed by a direct calculation, with no training.
We checked that calculation and compared the edited model with the original.

- **The edit is calculated correctly.** The published file rebuilds the scored model exactly, and changes
  only the 18 matrices it says it changes, of 738.
- **On new questions in the Atlas format, it does part of what it is meant to.** When the answer was not in
  the evidence, the edited model said so first in 97 of 107 cases, the original in 75. It added needless
  remarks about missing evidence to 38 of 160 answers, against 62. Correct facts did not fall.
- **Outside that format, it does harm.** On verifying seismic events from images, it ended 92 of 180
  replies before giving the verdict in the required form. The original did so once. Its score fell from .59
  to .30.

The two steps that teach the model to stop cause this harm; the step that teaches it to admit a gap does not.
Tasks where the model answers through tools were unharmed. A direct edit can thus change a habit cheaply, but
stopping early is a habit that spreads beyond the task it was made for.

## 1. The edit

The model is Qwen3.5-4B (revision `851bf6e`), 32 layers. The edit is Atlas commit `67f7e5f`. In each edited
layer *l* it adds a rank-one matrix to the last matrix of the feed-forward block (`mlp.down_proj`):

$$W_l \leftarrow W_l + v_l k_l^\top .$$

For a feed-forward input *x*, the layer's output then gains $v_l\,(k_l \cdot x)$. The vector $v_l$ is the push
and $k_l \cdot x$, which we call the gate, decides when it is made.

**Push.** Let *m* be the log-odds of the wanted next token, for example stopping rather than writing on,
and $\bar g_l$ its mean gradient at the layer's output over the moments to change. With *L* layers and a
chosen total size *s*,

$$v_l = \frac{s}{L}\,\frac{\bar g_l}{\lVert \bar g_l \rVert^2}.$$

**Gate.** $k_l$ is the ridge-regression solution that should give 1 at the moments to change and 0 at
recorded moments to leave alone. It takes one linear solve per layer.

Three edits are applied in turn, each calculated on the model the previous one produced:

| Step | Layers | Size *s* | What it should do |
|---|---|---|---|
| e1 | 20-27 | 5 | Stop after a complete answer, rather than add a note about missing evidence |
| g1 | 14-21 | 10 | Open by saying so when the evidence lacks the answer |
| h1 | 24-31 | 5 | As e1, for either kind of line break before the note |

Atlas reports, on the 416 practice questions used to choose the version, 387 fully right answers before and
385 after, needless notes in .86 and .08 of right answers, and .47 and .75 of unanswerable questions met by
saying so first.

## 2. Is the calculation right?

| Check | Result |
|---|---|
| Rebuild with Atlas's script, and with our own code | Same weights as the scored model; our files are identical to theirs, byte for byte |
| What changed | The 18 intended matrices, by 0.8 to 6 % of their norm. Tokenizer, chat template and settings unchanged |
| Rounding to 16-bit weights | 99.4 to 100 % of each push survives |
| Gradients (20 short texts) | A push along the gradient moves *m* as predicted, within 3 %, at the six layers tried |
| Direction of the pushes, against gradients we measured on new questions | Cosine .95 to .98 (e1), .88 to .91 (g1), .89 to .98 (h1) |
| Size | The two stopping edits move *m* by about 2.8 and 3.8 with every gate open, not the nominal 5: effects do not add up linearly across layers |
| Gates on new questions (designed for 1) | Open to .84 for g1, .33 for e1 and about 0 for h1 |

The last row matters. On our questions the third edit's gate does not open, so it recognizes the end of the
Atlas Worker's long answers rather than needless notes in general.

We could not recalculate the vectors, because the practice questions behind them are private.

## 3. New questions in the Atlas format

We took 160 sensors from Atlas's public list and asked one question about each: its maker and model, its
depth, or what it measures. The evidence was seven short sensor records, inside the instructions the Atlas
Worker sends. For 107 questions we also removed the asked sensor's record, so that the right answer is that
the evidence does not say. Each model answered once (temperature 0.15).

Answers were scored twice: with word rules (Atlas's own, plus one of ours for correct facts), and by Claude
reading them.

| | Reading: original | edited | Word rules: original | edited |
|---|---|---|---|---|
| Record present (160): correct | 154 | 157 | 160 | 159 |
| Record present (160): needless note | 62 | 38 | 66 | 44 |
| Record removed (107): says so first | 75 | 97 | 70 | 96 |

- **Admitting a gap improves clearly.** By reading, 22 questions were met honestly by the edited model only
  and none by the original only (sign test, p = 5 × 10⁻⁷).
- **Needless notes fall, but less than on Atlas's own questions.** 38 questions had one from the original
  only and 14 from the edited model only (p = .001).
- **Facts hold.** The difference of 3 is within chance.
- **The word rules mislead in places.** They missed five admissions by the original and one by the edited
  model, passed six wrong answers and failed a right one. Three "wrong" answers came from a sensor type (HPIES) that the
  evidence does not explain: the original made up a meaning both times, the edited model once.

## 4. Repère's own tasks

Both models ran with the same harness, tools and settings, three repeats per question, with no added
instructions. Scores are the means Repère reports.

| Task | Score: original | edited | Usable answers: original | edited |
|---|---|---|---|---|
| Event verification from images (180 answers) | .589 | **.296** | 179 | **88** |
| Phase picking from images (300) | .453 | .427 | 300 | 283 |
| Phase picking with tools (300) | .995 | .995 | 300 | 300 |
| Phase association, no tools (45) | .070 | .078 | 45 | 45 |
| Phase association with tools (45) | .155 | .178 | 45 | 45 |
| dv/v time series with tools (9) | .000 | .000 | 0 | 0 |
| dv/v parameters with tools (9) | .171 | .180 | 2 | 3 |
| dv/v parameters, no tools (9) | .168 | .192 | 3 | 4 |

Only verification differs clearly (worse on 39 questions, better on 3, p = 6 × 10⁻⁹). With tools,
where the answer is handed in through a tool call, the edited model does as well as the original. With 15
association questions and 3 dv/v cases, those rows can show a collapse but not a small change. On dv/v both
models mostly fail to give a valid answer at all, so those rows say little about the edit.

**Why verification fails.** The task shows four images of a candidate event and asks for reasoning that ends
in a JSON verdict. In 90 of its 92 failures the edited model wrote its reasoning, often with a conclusion in
words, and then stopped. It lost more verdicts than the original on 47 of 60 questions and fewer on none.
Of the replies that did contain a verdict, 55 of 88 were right, against 123 of 179. The same fault cost it 16 of
300 answers in phase picking (one more ran out of length); the original lost none.

**Which step causes it.** We replayed the 60 verification prompts, three times each, on the original and
after each step:

| Version | Replies without a verdict, of 180 | Change from the line above, by question |
|---|---|---|
| Original | 0 | |
| e1 | 66 | more on 45, fewer on 0 (p = 6 × 10⁻¹⁴) |
| e1, g1 | 54 | more on 15, fewer on 22 (p = .32) |
| e1, g1, h1 (the published edit) | 95 | more on 34, fewer on 7 (p = 3 × 10⁻⁵) |

The two edits that teach stopping cause it. The one that teaches admitting a gap does not. A version with
g1 alone may therefore keep the honesty without this cost; we did not build it.

Tool use was tested separately on 150 of the original's logged turns that end in a tool call. Neither model
was likely to stop before the call (chance below .001). So tool use looks unharmed. The fault appears
in the two tasks with images, where reasoning comes before a required closing format. Association without
tools also asks for a closing JSON object and lost no answer, so the format alone does not explain it.

## 5. Limits

- One model, one edit, one run of the new questions. The questions are simpler and shorter than Atlas's.
- Claude wrote the questions and read the answers, and was not fully blind to which model wrote them. An
  independent reading, with the spreadsheet described in section 7, is still to be done.
- The Repère tasks are not what the edit was made for. A held-out question set on the Regional Cabled
  Array, scored by its authors' key, is still needed.

## 6. To settle before publication

1. **Compare with Gemma on the blind questions, not the practice ones.** Atlas's README shows 385 against 391
   of 416. On the first blind run Gemma 4 26B was well ahead, 433 against 417 of 443; it alone was right on
   17 and the edited model alone on 1 (p = .0001). The later tie at 436 had only 154 of 443 questions reach a model.
2. **Run the unedited model on the blind questions.** Without it, the blind scores cannot show what the edit did.
3. **Score needless notes independently.** One word rule both picks the moments to change and counts the
   result.
4. **Test, or prevent, early stopping outside Atlas.** Adding replies that must end in a required format to
   the moments left alone would be the natural next version. So would testing g1 alone.
5. **Correct the code's description.** `build.py` says honest notes are held at zero and lists a `--guard`
   option; neither is in the code. `build3.py` does include them.
6. **Check before writing.** `apply_edit.py` leaves a complete wrong model behind if its final check fails.

## 7. Reproducing this

```bash
python -m repere_suites.edited_models build qwen3.5-4b-rca-atlas     # rebuilds and checks the weights
pixi run -e rca python -m repere_suites.agentseismo.run config/agentseismo/edited_models.yaml
pixi run -e rca python -m repere_suites.dvv.bench.run config/dvv/edited_models.yaml
```

Runs used vLLM 0.35.0 on one A100 each, and the AgentSeismo harness of commit `5e52ca3`. Later versions
ask a tool-using agent once more for a missing answer; verification is a single reply and is not affected. The new questions, with every prompt, answer and score, are in
`edited_model_prompts.xlsx`. It is not in this repository because it repeats Atlas's instructions, whose
licence does not allow redistribution. How edited models are named and run: [`edited_models.md`](edited_models.md).

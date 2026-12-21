# Chat templates that replace a model's own

A chat template turns the list of messages and tools into the text the model
reads. A few shipped templates do not show the model how to call a tool in the
way the harness sends messages. When a template is listed here, the model server
uses it in place of the model's own. Its SHA-256 is recorded in every run's
`run.json`.

| File | Model | Change from the shipped template |
|---|---|---|
| `olmo3-7b_tools.jinja` | allenai/Olmo-3-7B-Instruct @ 6e5971d9 (upstream sha256 f5186d42…) | see below |
| `olmo3.1-32b_tools.jinja` | allenai/Olmo-3.1-32B-Instruct @ ac0587e4 (upstream sha256 49a944c9…) | see below |

**The OLMo 3 change.** The shipped template tells the model to "output any
function calls within `<function_calls></function_calls>` XML tags" only when
there is no system message. The harness always sends a system message, so the
model saw the tool list but was never told how to call a tool. In the first
base-case sweep (2026-12-20) both OLMo models made no tool calls at all. The
replacement adds the same sentence, word for word, to the system-message
branch. Nothing else changes.

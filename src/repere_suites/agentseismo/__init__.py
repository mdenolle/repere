"""AgentSeismo evaluation sets (Hugging Face, AgentSeismo/*) run as Repère tasks.

Three public test sets, each downloaded at a pinned revision into $HF_HOME and
never copied into this repository (CC BY-NC 4.0):

- ``phase_association``: choose PyOcto minimum-pick thresholds and a velocity model
  for a study region (15 cases, text).
- ``phase_picking``: pick P and S arrival samples from a seismogram image (400
  images: 100 traces at 4 window lengths).
- ``event_verification``: decide from a station map and three move-out plots whether
  a catalog candidate is a real seismic event (60 test events, 4 images each).

All labels are public, so these are practice sets: report them as such. See
docs/agentseismo_in_repere.md.
"""

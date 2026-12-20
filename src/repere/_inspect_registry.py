"""Inspect AI plugin entry point: registers Repère's sandbox types in any Inspect process.

Without this, a process that reads a log (or runs a task by name) without having
imported repere.bwrap_sandbox warns that the 'repere_bwrap' sandbox is unknown.
"""
from repere import bwrap_sandbox  # noqa: F401  (import registers @sandboxenv("repere_bwrap"))

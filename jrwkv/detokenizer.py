# SPDX-License-Identifier: Apache-2.0
"""Compatibility imports; streaming decoding lives in jrwkv.io."""

from jrwkv.io import (
    IncrementalDetokenizer as IncrementalDetokenizer,
)
from jrwkv.io import (
    RequestOutput as RequestOutput,
)
from jrwkv.io import (
    StopMatcher as StopMatcher,
)
from jrwkv.io import (
    stop_automaton as stop_automaton,
)

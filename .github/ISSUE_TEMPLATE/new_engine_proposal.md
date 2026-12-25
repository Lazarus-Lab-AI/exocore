---
name: New Engine Proposal
about: Propose a new deterministic engine for ExoCore (or discuss plugin vs. core fit)
title: "[Engine Proposal]: "
labels: ["enhancement", "engine-proposal"]
assignees: []
---

> **Tip:** Before proposing a core built-in engine, consider prototyping it first in 60 seconds as a zero-fork drop-in plugin using `exocore scaffold-engine <engine_id> --out-dir ./my_plugins --with-test` and `--plugin-dir ./my_plugins`. See [`EXTENDING.md`](../../EXTENDING.md).

## Proposed Engine Overview

- **Proposed `engine_id`:** (lowercase snake_case, e.g., `structural_acoustics_solver`)
- **Proposed OpenAI `tool_name`:** (`<= 64` chars, `^[a-zA-Z0-9_-]{1,64}$`)
- **Target Tier:** [ ] `domain` (default) · [ ] `superstack` · [ ] Zero-fork community plugin example
- **Workflow Group:** (e.g., Physics/Materials, Math/Formal Proofs, Coding/SWE, Data/Finance/Law, Robotics/CAD, Security/Crypto, Electrical/Hardware, Test-Time Compute)
- **Dependency Requirement:** [ ] Pure Python stdlib + NumPy (`requires_scipy=False`) · [ ] Optional SciPy (`requires_scipy=True`)

## Problem Solved & Deterministic Verification

<!-- What exact mathematical, physical, formal, or engineering computation does this engine verify deterministically that an LLM alone cannot guarantee? -->

## Planned Actions & Parameters

| Action Name | Inputs | Verified Deterministic Output |
| :--- | :--- | :--- |
| `default_action` | | |
| `self_cert` | `{}` | Non-vacuous invariant verification (`ok: true`) |

## Sound-DNF Routing & Zero-Drift Plan

- **Canonical Probe Prompt:** *(must rank this engine `#1` without colliding with existing 265 engines)*
- **Proposed High-Precision Signals:** *(literal-anchored regexes with `always_on_rules == 0` and `0/100` casual-chat false fires)*

## Original Code & Citation Checklist

- [ ] 100% original MIT implementation (zero copied third-party or copyleft-licensed code)
- [ ] Zero heavy ML frameworks (`torch`, `tensorflow`, `jax`), zero `eval`/`exec`/`pickle`/`shell=True`
- [ ] Strict finite RFC-8259 JSON (`allow_nan=False`) and fail-closed unknown action/input handling
- [ ] Academic papers, textbooks, or open standards to cite in [`REFERENCES.md`](../../REFERENCES.md):
  - 

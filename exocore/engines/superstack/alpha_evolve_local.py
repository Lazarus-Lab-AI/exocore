#!/usr/bin/env python3
"""Local AlphaEvolve-Style Evolutionary Program & Algorithm Discovery Engine.

Inspired by Google DeepMind's AlphaEvolve (arXiv:2506.13131, arXiv:2608.16884) &
Refining-Over-Resampling (2026):
  Instead of single-shot generation, maintains a diverse elite archive (MAP-Elites /
  fitness-ranked islands) of candidate implementations, mutates/combines elite solutions
  using local OpenAI-compatible LLMs (fast explorer: Inkling/Qwen/Glimmer + frontier
  refiner: Frontier-MoE), and evaluates EVERY candidate deterministically in a locked
  sandbox on BOTH correctness AND quantitative performance/quality metrics (runtime,
  operation count, accuracy, memory) — NEVER an ungrounded LLM-as-judge!
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping


@dataclass
class CandidateProgram:
    generation: int
    parent_id: str
    candidate_id: str
    proposer: str
    code: str
    passed_correctness: bool
    fitness: float
    metrics: dict[str, Any]
    error: str = ""


def extract_python_code(text: str) -> str:
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.DOTALL).strip()
    m = re.findall(r"```(?:python|py)\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    return m2[-1].strip() if m2 else cleaned


def evaluate_candidate_sandbox(
    code: str,
    evaluator_script: str,
    *,
    timeout_sec: float = 15.0,
) -> tuple[bool, float, dict[str, Any], str]:
    """Execute candidate + evaluator in isolated tmpdir.

    Evaluator script must print a final JSON line prefixed with `EVOLVE_METRICS:` containing
    at least `{"passed": bool, "fitness": float, ...}`.
    """
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, -1e9, {}, f"SyntaxError line {e.lineno}: {e.msg}"

    with tempfile.TemporaryDirectory(prefix="alpha_evolve_") as td:
        cand_path = Path(td) / "candidate.py"
        eval_path = Path(td) / "run_eval.py"
        cand_path.write_text(code, encoding="utf-8")
        eval_path.write_text(evaluator_script, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": td,
            "TMPDIR": td,
            "OMP_NUM_THREADS": "2",
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(eval_path)],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, -1e9, {}, f"Timeout after {timeout_sec}s"

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-500:]
            return False, -1e9, {}, err

        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith("EVOLVE_METRICS:"):
                try:
                    m = json.loads(ln.split("EVOLVE_METRICS:", 1)[1].strip())
                    passed = bool(m.get("passed"))
                    fitness = float(m.get("fitness", 0.0 if passed else -1e9))
                    if not (fitness == fitness and abs(fitness) < 1e300):  # reject NaN / inf!
                        return False, -1e9, {}, "Evaluator emitted non-finite fitness"
                    return passed, fitness, m, ""
                except Exception as e:
                    return False, -1e9, {}, f"Malformed EVOLVE_METRICS JSON: {e}"
        return False, -1e9, {}, "Evaluator did not emit EVOLVE_METRICS JSON line"


def _openai_propose(
    endpoint_cfg: dict[str, str],
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.4,
    max_tokens: int = 1536,
    timeout: int = 300,
) -> str:
    hdrs = {"Content-Type": "application/json"}
    if endpoint_cfg.get("api_key"):
        hdrs["Authorization"] = f"Bearer {endpoint_cfg['api_key']}"
    req = urllib.request.Request(
        f"{endpoint_cfg['url'].rstrip('/')}/v1/chat/completions",
        data=json.dumps({
            "model": endpoint_cfg["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


class LocalAlphaEvolve:
    """Deterministic verifier-grounded evolutionary optimizer over local model ensembles."""

    def __init__(
        self,
        problem_spec: str,
        seed_code: str,
        evaluator_script: str,
        *,
        proposer_fn: Callable[[str, str, float, int], tuple[str, str]],
        elite_archive_size: int = 4,
        eval_timeout_sec: float = 15.0,
    ):
        self.problem_spec = problem_spec
        self.evaluator_script = evaluator_script
        self.proposer_fn = proposer_fn
        self.elite_archive_size = max(2, int(elite_archive_size))
        self.eval_timeout_sec = float(eval_timeout_sec)
        self.archive: list[CandidateProgram] = []
        self.history: list[CandidateProgram] = []

        # Evaluate seed baseline first (real measured starting fitness!)
        ok, fit, metrics, err = evaluate_candidate_sandbox(seed_code, evaluator_script, timeout_sec=self.eval_timeout_sec)
        seed_cand = CandidateProgram(
            generation=0,
            parent_id="none",
            candidate_id="gen0_seed",
            proposer="seed",
            code=seed_code,
            passed_correctness=ok,
            fitness=fit,
            metrics=metrics,
            error=err,
        )
        self.history.append(seed_cand)
        self._update_archive(seed_cand)

    def _canonical_ast_sig(self, code: str) -> str:
        try:
            return ast.dump(ast.parse(code), include_attributes=False)
        except SyntaxError:
            return code.strip()

    def _update_archive(self, cand: CandidateProgram) -> None:
        # Preserve indentation-sensitive Python AST identity (never collapse whitespace!)
        sig_new = self._canonical_ast_sig(cand.code)
        if any(self._canonical_ast_sig(c.code) == sig_new for c in self.archive):
            return
        self.archive.append(cand)
        # Once any passing candidate exists, evict failing seeds so broken parents never steal slots
        if any(c.passed_correctness for c in self.archive):
            self.archive = [c for c in self.archive if c.passed_correctness]
        self.archive.sort(key=lambda c: (c.passed_correctness, c.fitness), reverse=True)
        self.archive = self.archive[: self.elite_archive_size]

    def run(self, generations: int = 4, children_per_gen: int = 2) -> dict[str, Any]:
        t0 = time.perf_counter()
        seed_fit = self.history[0].fitness
        seed_ok = self.history[0].passed_correctness

        for gen in range(1, generations + 1):
            for c_idx in range(children_per_gen):
                parent = self.archive[c_idx % len(self.archive)]
                # Alternate exploit (low temp) vs explore (higher temp) across children
                temp = 0.15 if (c_idx % 2 == 0) else 0.55
                feedback = (
                    f"Parent passed={parent.passed_correctness}, fitness={parent.fitness}, metrics={json.dumps(parent.metrics)}"
                    if parent.passed_correctness
                    else f"Parent FAILED with error:\n{parent.error}"
                )
                sys_p = (
                    "You are an algorithmic evolution engine. Propose a strictly better, faster, or cleaner "
                    "Python implementation of `candidate.py` that passes ALL correctness checks and maximizes `fitness`. "
                    "Output ONLY a single ```python code block."
                )
                usr_p = (
                    f"Problem Specification:\n{self.problem_spec}\n\n"
                    f"Current Elite Parent ({parent.candidate_id}):\n```python\n{parent.code}\n```\n"
                    f"Measured Evaluator Result: {feedback}\n\n"
                    f"Generation {gen}, Child {c_idx}: mutate or redesign the algorithm to strictly improve fitness while preserving 100% correctness."
                )
                try:
                    proposer_name, raw_out = self.proposer_fn(sys_p, usr_p, temp, gen)
                except Exception as exc:
                    cand = CandidateProgram(
                        generation=gen, parent_id=parent.candidate_id, candidate_id=f"gen{gen}_c{c_idx}",
                        proposer="proposer_error", code="", passed_correctness=False, fitness=-1e9,
                        metrics={}, error=f"Proposer error: {exc}",
                    )
                    self.history.append(cand)
                    continue
                new_code = extract_python_code(raw_out)
                ok, fit, metrics, err = evaluate_candidate_sandbox(
                    new_code, self.evaluator_script, timeout_sec=self.eval_timeout_sec
                )
                cand = CandidateProgram(
                    generation=gen,
                    parent_id=parent.candidate_id,
                    candidate_id=f"gen{gen}_c{c_idx}",
                    proposer=proposer_name,
                    code=new_code,
                    passed_correctness=ok,
                    fitness=fit,
                    metrics=metrics,
                    error=err,
                )
                self.history.append(cand)
                if ok:
                    self._update_archive(cand)

        best = self.archive[0]
        doc = {
            "schema_version": "exocore.alpha_evolve_local.v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "generations": generations,
            "total_evaluated": len(self.history),
            "seed_passed": seed_ok,
            "seed_fitness": seed_fit,
            "best_candidate_id": best.candidate_id,
            "best_passed": best.passed_correctness,
            "best_fitness": best.fitness,
            "fitness_gain": round(best.fitness - seed_fit, 6) if (seed_ok and best.passed_correctness) else None,
            "best_metrics": best.metrics,
            "best_code": best.code,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        doc["sha256"] = hashlib.sha256(json.dumps(doc, sort_keys=True).encode("utf-8")).hexdigest()
        return doc


if __name__ == "__main__":
    print("Local AlphaEvolve Evolutionary Optimizer ready.")


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_alpha_evolve_local",
        "description": (
            "Local AlphaEvolve-style verifier-grounded evolutionary program optimizer with "
            "AST-deduplicated MAP-Elites archive and isolated subprocess quantitative evaluation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["evolve_demo", "evaluate_candidate"],
                    "default": "evolve_demo",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> dict[str, Any]:
    """Unified ExoCore deterministic dispatcher for Local AlphaEvolve Evolutionary Optimizer."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'evolve_demo')
        if act == "evolve_demo":
            seed_code = (
                "def count_pairs_with_sum(nums, target):\n"
                "    ops = 0\n"
                "    total = 0\n"
                "    n = len(nums)\n"
                "    for i in range(n):\n"
                "        for j in range(i + 1, n):\n"
                "            ops += 1\n"
                "            if nums[i] + nums[j] == target:\n"
                "                total += 1\n"
                "    return total, ops\n"
            )
            evaluator_script = (
                "import json\n"
                "from candidate import count_pairs_with_sum\n"
                "cases = [([1, 2, 3, 4, 5, 6], 7, 3), ([2, 2, 2, 2], 4, 6), (list(range(1, 41)), 41, 20)]\n"
                "total_ops = 0\n"
                "ok = True\n"
                "for arr, tgt, exp in cases:\n"
                "    ans, ops = count_pairs_with_sum(arr, tgt)\n"
                "    if ans != exp:\n"
                "        ok = False\n"
                "    total_ops += int(ops)\n"
                "fitness = 1000.0 / max(1, total_ops) if ok else -1e6\n"
                "print('EVOLVE_METRICS:' + json.dumps({'passed': ok, 'fitness': round(fitness, 6), 'total_ops': total_ops}))\n"
            )
            candidates = [
                (
                    "deterministic_proposer_sort",
                    "```python\n"
                    "def count_pairs_with_sum(nums, target):\n"
                    "    counts = {}\n"
                    "    ops = 0\n"
                    "    total = 0\n"
                    "    for x in nums:\n"
                    "        ops += 1\n"
                    "        total += counts.get(target - x, 0)\n"
                    "        counts[x] = counts.get(x, 0) + 1\n"
                    "    return total, ops\n"
                    "```",
                ),
                (
                    "deterministic_proposer_alt",
                    "```python\n"
                    "def count_pairs_with_sum(nums, target):\n"
                    "    seen = {}\n"
                    "    ops = 0\n"
                    "    total = 0\n"
                    "    for x in nums:\n"
                    "        ops += 1\n"
                    "        need = target - x\n"
                    "        if need in seen:\n"
                    "            total += seen[need]\n"
                    "        seen[x] = seen.get(x, 0) + 1\n"
                    "    return total, ops\n"
                    "```",
                ),
            ]
            call_idx = {"i": 0}

            def _proposer(sys_p: str, usr_p: str, temp: float, gen: int) -> tuple[str, str]:
                item = candidates[call_idx["i"] % len(candidates)]
                call_idx["i"] += 1
                return item

            evo = LocalAlphaEvolve(
                problem_spec="Count unordered pairs (i < j) summing to target while minimizing operations.",
                seed_code=seed_code,
                evaluator_script=evaluator_script,
                proposer_fn=_proposer,
                elite_archive_size=4,
                eval_timeout_sec=10.0,
            )
            res = evo.run(generations=int(p.get("generations", 1)), children_per_gen=int(p.get("children_per_gen", 2)))
            out: dict[str, Any] = {
                "ok": bool(res.get("best_passed") and (res.get("fitness_gain") or 0.0) > 0.0),
                "engine": "alpha_evolve_local",
                "action": act,
                "result": res,
            }
        elif act == "evaluate_candidate":
            ok, fit, metrics, err_msg = evaluate_candidate_sandbox(
                str(p.get("code", "")),
                str(p.get("evaluator_script", "")),
                timeout_sec=float(p.get("timeout_sec", 10.0)),
            )
            out = {
                "ok": bool(ok),
                "engine": "alpha_evolve_local",
                "action": act,
                "passed": ok,
                "fitness": fit,
                "metrics": metrics,
                "error": err_msg,
            }
        else:
            out = {"ok": False, "engine": "alpha_evolve_local", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "alpha_evolve_local", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err

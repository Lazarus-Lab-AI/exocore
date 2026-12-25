# Security Policy — ExoCore

## Architectural Security Invariants

ExoCore is built from the ground up as a **local-first, zero-mutation, fail-closed exoskeleton** for OpenAI-compatible local LLM servers (`llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `LM Studio`). Every release enforces the following machine-checked invariants:

1. **Zero Base Weight Mutation (`base_weight_mutation == 0.0`, `core_diff == 0.0`)**
   - ExoCore never edits, fine-tunes, or mutates upstream LLM checkpoints or GGUF files.
   - All adapters, buses, routers, and verification sidecars run out-of-band over standard HTTP/JSON or pure in-process NumPy/stdlib calls.

2. **Zero Dynamic Code Execution**
   - Zero calls to `eval()`, `exec()`, `pickle.load`/`loads()`, `marshal.loads()`, unsafe `yaml.load()`, or `subprocess(..., shell=True)` anywhere in the codebase.
   - All math evaluators, proof checkers, schema compilers, and code-graph parsers operate strictly on parsed ASTs with allowlisted node types.

3. **Loopback-Only External Adapters (SSRF Prevention)**
   - External bridge specifications (upstream LLM server, ComfyUI, Blender/UE5 remote bridges, local search/grounding endpoints) strictly validate loopback addresses (`127.0.0.1`, `localhost`, `::1`) by default and reject link-local cloud metadata endpoints (`169.254.169.254`), raw public IPs, `file://` schemes, and path traversal sequences.
   - Optional non-loopback upstream forwarding in `exocore serve` requires explicit operator opt-in (`--allow-non-loopback-upstream`).

4. **Strict Root Confinement**
   - Every engine that reads or writes workspace files or certification receipts enforces canonical `Path.resolve()` confinement inside the ExoCore workspace root or an explicitly configured `EXOCORE_WORK_DIR`, rejecting `..` parent traversal, null bytes, symlink escapes, and OS system directories (`/etc`, `/var`, `/usr`, `/System`, `/Library`, `/proc`, `/sys`).

5. **Finite RFC-8259 JSON & SHA-256 Witness Receipts**
   - Every engine rejects `NaN`, `Infinity`, `-Infinity`, excessive nesting depth, and oversized payloads fail-closed, serializing strict `allow_nan=False` JSON stamped with deterministic SHA-256 integrity digests.

6. **Optional Constant-Time Bearer Authentication**
   - `exocore serve` supports `--api-key-file` (or `EXOCORE_API_KEY`) verified with `hmac.compare_digest` returning strict HTTP `401 Unauthorized` on missing/invalid tokens. API keys are never echoed in logs, traces, or health endpoints.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `1.x`   | Yes       |

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public GitHub issue:

- **Contact:** Lazarus Lab AI / Lance Duncan (via GitHub Private Vulnerability Reporting on `Lazarus-Lab-AI/exocore`).
- **Response target:** Initial acknowledgement within 72 hours, with a root-cause assessment and remediation plan once reproduced.
- Please include reproduction steps, affected module/endpoint, and impact scope.

# Contributing

Thank you for considering a contribution to Tensor Ring Decomposition (TRD). Contributions should improve numerical correctness, reproducibility, interoperability, performance measurement, reliability or documentation.

## Current project status

The repository contains implementation, tests, examples and benchmark tooling, but release readiness is not established. Check the [current Actions results](https://github.com/shreyashjagtap157/tensor-ring-decomposition/actions) before relying on any revision. Do not describe a feature or benchmark as verified unless you can reproduce it.

## Useful contribution areas

- Tensor-ring factorization mathematics and numerical stability.
- `TensorRingEmbedding` correctness and PyTorch interoperability.
- Rank selection, ALS/SVD initialization and conversion paths.
- Memory, latency, training-cost and model-quality benchmarks.
- Serialization, quantization and export compatibility.
- Installation, dependency, CI and security reliability.
- Documentation and minimal reproducible examples.

## Development and validation

Use a clean checkout and isolated Python environment. The package metadata declares Python 3.9+, PyTorch 2.0+, safetensors 0.4+ and NumPy 1.24+; check `pyproject.toml` for the current supported matrix and optional extras.

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

For benchmark contributions, include:
- Exact hardware, OS, Python and dependency versions.
- Model/dataset provenance and licence.
- Full commands, seeds and configuration.
- Baseline and compressed model comparisons.
- Parameter/storage size, peak memory, latency and relevant quality metrics.
- Raw results or reproducible output artifacts.
- Limitations, variance and failed experiments.

Never infer production suitability from parameter compression ratio alone.

## Pull requests

- Keep changes focused and explain the problem they solve.
- Link related issues and identify compatibility impact.
- Add regression tests for bug fixes and tests for new behavior.
- Do not silently change public APIs, numerical defaults or serialized formats.
- Do not commit credentials, private datasets, model weights or generated benchmark artifacts without checking size and redistribution rights.
- Report exact checks run; mark unrun checks explicitly.
- Do not claim that a failing workflow passed.

## AI-assisted contributions

AI-assisted research, design, code, tests and documentation are permitted when disclosed. Contributors remain responsible for every submitted line and claim.

In the pull request description, state:
- Whether generative AI or coding agents were used.
- The tool/model and version where practical.
- Which parts they assisted with (research, design, code, tests, documentation or review).
- What human review and independent validation were performed.

Do not submit autonomous bulk changes, unverified generated code, fabricated test evidence, secrets, or material with unknown provenance. Contributors must understand and be able to explain their changes, verify source and licence compatibility, run relevant tests, inspect security implications and respond personally to review feedback.

If no generative AI was used, say: "AI assistance: none."

## Security

Do not report exploitable vulnerabilities in public issues. Use GitHub's private vulnerability reporting if enabled, or contact the repository owner through the contact method listed on the GitHub profile. Include affected versions, impact and a minimal reproduction without exposing real credentials or user data.

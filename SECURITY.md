# Safe local use

This project is an experimental training harness. Use synthetic requests, trusted Python mocks and a dedicated virtual environment. Never give a mock production credentials or access to real devices, accounts or services.

- Review the configuration, Python mock file and any local conversion scripts before running them. The harness executes these files with your account permissions. The evaluation worker separates mock state but has no OS-level security boundary.
- Keep app-specific data under `private/` and use `tools.local.yaml`. The bundled `tools.yaml` and `examples/` are public, tracked files. Git ignore rules cannot protect edits to tracked files.
- Local traces contain prompts, labels and model outputs. Treat reports, traces, registry files, replay data and exported weights as private. Inspect staged changes with `git diff --cached` before sharing. Confirm that you have permission to distribute any data or weights separately.
- Use trusted model sources. The default Transformers path uses built-in model support and cached weights. Review optional third-party engines and model formats before use.

## Reporting a concern

Use GitHub's private vulnerability reporting option under the repository's Security tab if available. Otherwise contact the maintainer privately or open a public issue requesting a private contact channel without disclosing details. Never post tokens, private training examples, raw traces or exploit details in an issue. Revoke any accidentally exposed credential immediately.

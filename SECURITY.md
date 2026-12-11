# Security policy

## Supported versions

dino is pre-1.0. Security fixes go into the latest release and `main` only.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's
private reporting instead: on the repository page, open the **Security** tab
and choose **Report a vulnerability**.

Include what you found, how to reproduce it, and the version or commit. You
should get a first reply within a week. Once a fix is released, the report is
published as a GitHub security advisory with credit, unless you prefer
otherwise.

## Things to know when deploying

- `dino serve` has **no authentication**. It listens on `127.0.0.1` unless you
  pass `--host`. Do not expose it to a network you do not trust without a
  reverse proxy that adds authentication and TLS.
- Model files are parsed from disk. Only load weights, tokenizers and chat
  templates from sources you trust; a malformed file should produce an error,
  and anything that instead crashes or misbehaves is worth reporting.
- `dino pull` reads `HF_TOKEN` from the environment and sends it only to
  huggingface.co.

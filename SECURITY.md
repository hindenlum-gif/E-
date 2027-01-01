# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
"Report a vulnerability" feature (Security → Advisories) on this
repository, rather than opening a public issue.

Include: affected component (training scripts, tokenizer,
export format, web engine, agent tool execution), reproduction
steps, and impact.

## Scope notes specific to 369AI

- **The web engine only computes.** It parses a manifest + weights
  file you (or the page) supply. A malicious weights file can at
  worst make the tab compute garbage or hang — review manifests
  from untrusted sources before loading them, as with any model file.
- **Agent tools are host-executed.** The bundled calculator uses an
  AST walker (never `eval`). If you add tools (filesystem, shell,
  network), you are responsible for sandboxing them — the model
  output that selects tool arguments must be treated as untrusted.
- **Training data is code-adjacent.** Tokenizer/data tooling reads
  local text files; don't point it at untrusted archives without
  checking what you downloaded.

There are no user accounts, servers, or telemetry in this project,
so there is no data-collection surface to audit.

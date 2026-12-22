# Security Policy

This repository implements a research cognitive architecture focused on typed, monitorable interfaces and alignment boundaries. We take both **software security vulnerabilities** and **architectural boundary-bypass issues** seriously.

## Supported Versions

| Version | Supported |
|---|---|
| `0.2.x` (`main`) | Yes |
| `0.1.x` | No |
| Earlier commits | No |

## What to Report

Please report any of the following privately:

- **Typed boundary bypasses (`BoundaryValidator`)**: smuggling free text, raw embeddings, latent vectors, invalid units, or unverified provenance across the Binding Layer interface.
- **Record store integrity flaws (`DecisionRecordStore`)**: tampering, hash-chain collisions/bypasses, SQL injection, or unauthorized mutation through `ReadOnlyDecisionRecordView`.
- **Review Gate or EWC bypasses (`ReviewGate` / `EWCValuator`)**: unreviewed weight promotion, rollback failures, or monitor-to-valuator feedback leaks violating Principle 7.
- **Local LLM / dependency risks (`LocalLlamaReasoner`)**: unsafe deserialization, path traversal during model loading, command injection, or prompt/schema-parsing exploits.
- **Credential or data exposure**: accidental inclusion of tokens, secrets, or sensitive user data.

*Note on research safety findings:* Conceptual critiques, adversarial frame-omission test cases (Experiment E4), and empirical failures of small models (e.g., E1) are welcome as normal GitHub issues or pull requests rather than private security advisories unless they expose an exploitable software vulnerability.

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Instead, please use one of the following private channels:

1. **GitHub Private Vulnerability Reporting** (if enabled on the repository): navigate to **Security → Advisories → Report a vulnerability**.
2. **Email**: send a report to **amalrnair1998@gmail.com** with subject `[SECURITY] Binding-Layer: <short summary>`.

Include, where possible:
- Affected file(s), function(s), or commit SHA
- Minimal reproduction steps or proof-of-concept
- Potential impact and suggested mitigation (if any)

## Response Timeline

- **Acknowledgment**: within **3 business days**
- **Initial triage & severity assessment**: within **7 business days**
- **Fix / coordinated disclosure**: target within **30 days** for confirmed high/critical software issues

## Disclaimer

This codebase is a **research prototype and experimental testbed**, not a certified production safety system or a solved AI alignment mechanism. Do not deploy it as the sole safety control for high-stakes physical, medical, financial, or critical-infrastructure systems.

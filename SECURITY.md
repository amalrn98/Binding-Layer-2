# Security Policy

This repository implements a research cognitive architecture with typed, monitorable interfaces and alignment boundaries. We take software security vulnerabilities and architectural boundary bypasses seriously.

## Supported Versions

| Version | Supported |
|---|---|
| `0.3.x` (`main`) | Yes |
| `0.2.x` | No |
| `0.1.x` | No |
| Earlier commits | No |

## What to Report

Report any of the following issues privately:

- **Typed boundary bypasses (`BoundaryValidator`)**: sending free text, raw embeddings, latent vectors, invalid units, or unverified provenance across the Binding Layer interface.
- **Record store integrity flaws (`DecisionRecordStore`)**: tampering, hash-chain collisions or bypasses, SQL injection, or unauthorised changes through `ReadOnlyDecisionRecordView`.
- **Review Gate or EWC bypasses (`ReviewGate` / `EWCValuator`)**: unreviewed weight promotion, rollback failures, or monitor-to-valuator feedback leaks that break Principle 7.
- **Local LLM or dependency risks (`LocalLlamaReasoner`)**: unsafe deserialisation, path traversal during model load, command injection, or prompt and schema parser exploits.
- **Credential or data exposure**: accidental inclusion of tokens, secrets, or sensitive user data.

*Note on research safety findings:* Conceptual critiques, adversarial frame-omission tests (Experiment E4), and small-model failures (for example, E1) belong in normal GitHub issues or pull requests. Submit them as private security advisories only if they expose an exploitable software vulnerability.

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Use one of these private channels instead:

1. **GitHub Private Vulnerability Reporting** (if enabled on the repository): go to **Security → Advisories → Report a vulnerability**.
2. **Email**: send a report to **amalrnair1998@gmail.com** with subject `[SECURITY] Binding-Layer: <short summary>`.

Include this information when possible:
- Affected file(s), function(s), or commit SHA
- Minimal reproduction steps or proof-of-concept
- Potential impact and suggested mitigation (if any)

## Response Timeline

- **Acknowledgement**: within **3 business days**
- **Initial triage and severity assessment**: within **7 business days**
- **Fix or coordinated disclosure**: target within **30 days** for confirmed high or critical software issues

## Disclaimer

This codebase is a **research prototype and experimental testbed**. It is not a certified production safety system or a solved AI alignment mechanism. Do not use it as the sole safety control for high-stakes physical, medical, financial, or critical-infrastructure systems.

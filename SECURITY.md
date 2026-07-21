# Security policy

## Supported versions

Security and safety fixes target the latest published MC-BRIDGE v1.x release. Reports should identify the affected release tag or commit.

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose local files, execute unintended commands, bypass dashboard path guards, or bind the dashboard unsafely to a network interface. Use GitHub's private vulnerability-reporting feature for this repository. If private reporting has not yet been enabled, open only a minimal, non-sensitive issue requesting a private contact channel; do not disclose vulnerability details publicly. Include the affected version, operating system, reproduction steps, and the smallest non-sensitive example that demonstrates the issue in the private report.

## Deployment boundary

The MC-BRIDGE Streamlit dashboard is designed for local use and binds to loopback by default. Do not expose it directly to an untrusted network. Remote deployment requires an authenticated reverse proxy or lab gateway and an explicit trusted-proxy configuration. Generated configuration files, logs, caches, and results may contain research parameters or local paths; review them before sharing.

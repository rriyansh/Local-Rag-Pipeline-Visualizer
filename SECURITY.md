# Security policy

## Supported versions

Security fixes target the latest release and the current `main` branch. This policy covers retrieval, ingestion, and the Streamlit application. Report vulnerabilities in linked projects to their own maintainers.

## Local deployment boundaries

Keep Streamlit bound to loopback unless you add an authenticated front end and
understand its data boundaries. The app intentionally displays source passages
and a raw/cleaned question comparison for local inspection. The optional
`ALLOW_REMOTE_OLLAMA` setting makes the configured remote endpoint a
recipient of question text sent for embedding and FAQ context sent for
generation. Do not treat prompt rules or basic masking as production data-loss
prevention.

## Report a vulnerability privately

Use [GitHub's private vulnerability reporting form](https://github.com/rriyansh/Local-Rag-Pipeline-Visualizer/security/advisories/new) if available. Otherwise, email the [maintainer's published contact address](mailto:riyanshs@proton.me) with a brief summary and ask for a private channel before sharing sensitive details.

Include the affected version or commit, the expected and observed behavior, potential impact, and reproducible steps using synthetic data. Do not post vulnerabilities, credentials, customer data, or unredacted logs in public issues or pull requests. Please coordinate public disclosure with the maintainer.

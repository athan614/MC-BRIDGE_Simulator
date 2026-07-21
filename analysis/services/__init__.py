"""UI-independent services for analysis orchestration and stage execution.

Stage runners may depend on this package; dashboard and plotting concerns should
not flow back into it. This keeps scientific workflows reusable from the CLI,
tests, and future front-ends.
"""

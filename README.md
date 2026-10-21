# SeedGuard
A Scalable, Secure and Usable System for SeedRobustness Evaluation of Deep Learning Pipelines

## Development Hooks

Install the repository's Git hooks once per clone:

```sh
git config --local core.hooksPath .githooks
```

Before each commit, the pre-commit hook checks Python syntax and runs the unit tests. The commit-msg hook enforces Conventional Commit subjects, such as `feat(metrics): add precision`.

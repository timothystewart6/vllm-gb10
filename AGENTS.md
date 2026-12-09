# Repository Agent Instructions

`AGENTS.md` is the canonical repository instruction source. Codex and supported
GitHub Copilot agent and review surfaces read it directly. `CLAUDE.md` imports
it, and `.github/copilot-instructions.md` points Copilot surfaces here. Keep
shared instructions in this file and do not duplicate them in tool-specific
files.

## Task-scoped discovery and evidence

Use [Repository guide and change reasoning](docs/repository-guide.md) for
pipeline boundaries, nontrivial changes, investigation, and validation.
Consult the relevant sections of `README.md` and `CONTRIBUTING.md` when
needed; a small documentation edit does not require full repository onboarding.

For substantive defects, compatibility issues, or new issues, inspect the
affected implementation, downstream consumers, relevant history, tests, open
and closed issues/PRs, and Actions evidence where available. Distinguish build
logic, automation, generated data, runner behavior, and upstream behavior.
Ground issue reports in the exact affected version or commit, expected and
actual behavior, reproduction evidence, and relevant logs or workflow URLs.
Link related work rather than creating duplicates.

## Verification and delivery

For behavior changes, reproduce defects with a failing test or documented
manual check, add or update regression coverage, and verify the fix. Every
behavior change must ship with a test; explain when a change has no testable
behavior.

Review the complete diff and run the applicable checks from the repository
guide. When automation generates files, validate the resulting repository
state, not only the pre-update branch. Update documentation and templates when
a process or invariant changes. State hardware-only or post-merge validation
that could not run. Follow existing CI and review requirements.

Before adding, removing, or changing a `versions.env` variable, read and follow
[Adding or changing a versions.env input](CONTRIBUTING.md#adding-or-changing-a-versionsenv-input).

Never hand-edit the versioned lockfiles under `locks/`. They are generated
outputs. The one rare exception is adding a new apt package seed to
`locks/apt-packages.txt` as a bare, unversioned name. Read and follow
[Adding an apt package](CONTRIBUTING.md#adding-an-apt-package) before touching
any lockfile.

Before changing release-monitor detection, fixtures, or PR creation, read and
follow [Automated release monitor lifecycle](CONTRIBUTING.md#automated-release-monitor-lifecycle).
Validation must apply a representative generated update and run the hosted
suite against that resulting repository state. Passing tests only against the
pre-update branch is not sufficient.

Do not treat a passing schema validation as complete integration. The variable
must participate in build revision accounting, build arguments, its consuming
script or lock seed, release metadata, documentation, and contract tests.

Preserve the trusted-runner boundary in
[Contributor CI security workflow](docs/contributor-ci-security.md). Pull
request code must never execute on the persistent Spark runner. `run-bump.yaml`
uses executable code only from trusted `main` and imports reviewed build inputs
as validated declarative data.

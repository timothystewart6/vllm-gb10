#!/usr/bin/env python3
"""Behavior tests for the missed-build-dispatch freshness guard.

The incident these tests lock down: on 2026-12-10 the squash merges of PR
#188 and PR #189 landed build-relevant changes on main (versions.env,
locks/, scripts/build-args.sh, scripts/render-metadata.sh) and GitHub
never dispatched build-image.yaml for either head. bd8985c (PR #189) has
zero workflow runs and zero check suites. The published image went stale
silently because the only build trigger was push + paths filtering.

The guard must detect that state and recover it: dispatch the trusted
build when a build-relevant change has no successful build, wait when a
build is already in flight, and fail loudly when main is stale behind a
failed attempt or a dispatch never materializes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "check-build-freshness.py"
SPEC = importlib.util.spec_from_file_location("check_build_freshness", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
# Register before exec so @dataclass can resolve the module for postponed
# annotations (importlib does not do this automatically).
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

# Real SHAs from the incident. bd8985c is the PR #189 squash merge that
# never triggered a build; aa06d6e is the head of the last successful
# build-image run (44616079407, 2026-11-19).
HEAD_SHA = "bd8985c698c9c0d0c5ed76e0c42c42b0f0792ddd"
BUILT_SHA = "aa06d6e" + "0" * 33
OTHER_SHA = "d3134a3" + "0" * 33

# The build-relevant files PR #189 actually changed.
INCIDENT_CHANGED_FILES = [
    "versions.env",
    "locks/python-bootstrap.txt",
    "locks/python-build.txt",
    "locks/python-runtime.txt",
]


def expect_error(function, text):
    try:
        function()
    except MODULE.FreshnessError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"Expected FreshnessError containing {text!r}")


def run(sha, *, status="completed", conclusion="success", branch="main", run_id=1):
    return {
        "id": run_id,
        "head_sha": sha,
        "head_branch": branch,
        "status": status,
        "conclusion": conclusion,
    }


def test_workflow_declares_paths_filter_the_guard_parses():
    workflow = (ROOT / ".github" / "workflows" / "build-image.yaml").read_text(
        encoding="utf-8"
    )
    patterns = MODULE.parse_build_relevant_patterns(workflow)
    assert patterns, "build-image.yaml must declare a paths filter"
    for expected in (
        "Dockerfile",
        "versions.env",
        "locks/**",
        "scripts/render-metadata.sh",
        "scripts/build-args.sh",
        "checksums/**",
    ):
        assert expected in patterns, patterns
    # The filter is scoped to build inputs; non-build paths must not be
    # treated as build-relevant.
    assert "tests/**" not in patterns
    assert "README.md" not in patterns


def test_path_matching_covers_filters_and_rejects_lookalikes():
    patterns = [
        "Dockerfile",
        "versions.env",
        "locks/**",
        "checksums/**",
        "scripts/render-metadata.sh",
        "scripts/build-args.sh",
    ]
    relevant = (
        "Dockerfile",
        "versions.env",
        "locks/python-runtime.txt",
        "locks/nested/deep.txt",
        "checksums/artifacts.sha256",
        "scripts/render-metadata.sh",
        "scripts/build-args.sh",
    )
    irrelevant = (
        # Lookalikes that must not match the exact-path patterns.
        "versions.envx",
        "versions.env.bak",
        "docs/versions.env",
        "Subdir/versions.env",
        "VERSIONS.ENV",
        "locks.txt",
        "lock/versions.env",
        "checksums.txt",
        "scripts/render-metadata.shx",
        "scripts/bump.sh",
        "README.md",
        "tests/test-build-freshness.py",
        ".github/workflows/build-image.yaml",
        "verify/run-verify.sh",
    )
    for path in relevant:
        assert MODULE.path_is_build_relevant(path, patterns), path
    for path in irrelevant:
        assert not MODULE.path_is_build_relevant(path, patterns), path


def test_incident_state_is_detected_as_stale_and_recovered():
    # The exact PR #189 state: main head bd8985c with versions.env and
    # locks changes, last successful build at aa06d6e, no run of any kind
    # for the head.
    decision = MODULE.decide(
        HEAD_SHA,
        BUILT_SHA,
        [run(BUILT_SHA, run_id=2)],
        INCIDENT_CHANGED_FILES,
    )
    assert decision.action == MODULE.DISPATCH, decision
    assert "bd8985c" in decision.detail


def test_fresh_when_head_matches_the_successful_build():
    decision = MODULE.decide(HEAD_SHA, HEAD_SHA, [run(HEAD_SHA)], [])
    assert decision.action == MODULE.FRESH, decision


def test_fresh_when_a_newer_successful_run_exists_for_head_even_if_not_latest():
    # A re-run of an older head succeeded after the head's build, so the
    # newest successful run is the older head, but the head itself already
    # has a successful build.
    runs = [
        run(BUILT_SHA, run_id=2),
        run(HEAD_SHA, run_id=1),
    ]
    decision = MODULE.decide(HEAD_SHA, BUILT_SHA, runs, INCIDENT_CHANGED_FILES)
    assert decision.action == MODULE.FRESH, decision


def test_fresh_when_drift_since_last_build_is_not_build_relevant():
    decision = MODULE.decide(
        HEAD_SHA,
        BUILT_SHA,
        [run(BUILT_SHA)],
        [],  # e.g. docs-only changes since the last build
    )
    assert decision.action == MODULE.FRESH, decision


def test_wait_when_a_build_for_head_is_already_in_progress():
    for status in ("queued", "in_progress", "waiting"):
        decision = MODULE.decide(
            HEAD_SHA,
            BUILT_SHA,
            [run(BUILT_SHA), run(HEAD_SHA, status=status, conclusion=None, run_id=2)],
            INCIDENT_CHANGED_FILES,
        )
        assert decision.action == MODULE.WAIT, (status, decision)


def test_failed_attempt_on_head_reports_stale_without_dispatch():
    # The head's build ran and failed. That failure is already loud in the
    # Actions UI; the guard must escalate (nonzero) instead of starting a
    # dispatch loop against a persistently failing build.
    decision = MODULE.decide(
        HEAD_SHA,
        BUILT_SHA,
        [run(BUILT_SHA), run(HEAD_SHA, conclusion="failure", run_id=2)],
        INCIDENT_CHANGED_FILES,
    )
    assert decision.action == MODULE.STALE_FAILED, decision


def test_missing_successful_build_dispatches_a_bootstrap_build():
    decision = MODULE.decide(HEAD_SHA, None, [], None)
    assert decision.action == MODULE.DISPATCH, decision
    assert "no successful image build" in decision.detail


def test_failed_bootstrap_attempt_reports_stale_without_dispatch():
    decision = MODULE.decide(
        HEAD_SHA,
        None,
        [run(HEAD_SHA, conclusion="failure", run_id=1)],
        None,
    )
    assert decision.action == MODULE.STALE_FAILED, decision


def test_decide_fails_closed_on_malformed_inputs():
    expect_error(
        lambda: MODULE.decide("not-a-sha", None, [], None),
        "40-character commit SHA",
    )
    expect_error(
        lambda: MODULE.decide(HEAD_SHA, "short", [], None),
        "40-character commit SHA",
    )
    expect_error(
        lambda: MODULE.decide(HEAD_SHA, None, [{"head_sha": 7}], None),
        "malformed",
    )


def test_context_requires_main_ref_and_valid_environment():
    base = {
        "GITHUB_REPOSITORY": "timothystewart6/vllm-gb10",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": HEAD_SHA,
    }
    context = MODULE.context_from_environment(dict(base), plan_only=True)
    assert context.repository == "timothystewart6/vllm-gb10"
    assert context.head_sha == HEAD_SHA
    assert context.plan_only is True

    expect_error(
        lambda: MODULE.context_from_environment(
            {**base, "GITHUB_REF": "refs/heads/fix/example"}, False
        ),
        "dispatch this workflow from main",
    )
    expect_error(
        lambda: MODULE.context_from_environment(
            {key: value for key, value in base.items() if key != "GITHUB_SHA"},
            False,
        ),
        "GITHUB_SHA",
    )
    expect_error(
        lambda: MODULE.context_from_environment(
            {**base, "GITHUB_REPOSITORY": "not-a-repo"}, False
        ),
        "owner/name",
    )
    expect_error(
        lambda: MODULE.context_from_environment(
            {**base, "GITHUB_SHA": "BD8985C"}, False
        ),
        "40-character commit SHA",
    )


def test_run_page_validation_rejects_unexpected_shapes():
    total, entries = MODULE.validate_run_page(
        {"total_count": 1, "workflow_runs": [run(HEAD_SHA)]}
    )
    assert total == 1
    assert len(entries) == 1
    expect_error(lambda: MODULE.validate_run_page("nope"), "unexpected shape")
    expect_error(
        lambda: MODULE.validate_run_page({"no_runs_key": True}),
        "unexpected shape",
    )
    expect_error(
        lambda: MODULE.validate_run_page(
            {"total_count": 1, "workflow_runs": [{"head_sha": 7}]}
        ),
        "malformed",
    )


def test_main_runs_walks_pages_and_filters_to_main():
    # A full first page (RUNS_PAGE_SIZE entries) must be followed by page 2,
    # the API order is newest-first, and fork-branch runs are excluded.
    page_one = [run(HEAD_SHA, run_id=101)]
    page_one += [run(BUILT_SHA, run_id=index) for index in range(98, 0, -1)]
    page_one.append(run(OTHER_SHA, run_id=999, branch="fix/example"))
    assert len(page_one) == MODULE.RUNS_PAGE_SIZE
    pages = {
        1: {"total_count": 101, "workflow_runs": page_one},
        2: {"total_count": 101, "workflow_runs": [run(BUILT_SHA, run_id=0)]},
    }

    class FakeRunner:
        def __init__(self):
            self.calls = []

        def run(self, args, *, check=True):
            self.calls.append(args)
            page = int(args[2].rsplit("page=", 1)[1])
            import json as json_module

            return MODULE.CommandResult(json_module.dumps(pages[page]))

    runner = FakeRunner()
    client = MODULE.GitHubClient(runner, "timothystewart6/vllm-gb10")
    runs = client.main_runs()
    assert [entry["id"] for entry in runs] == [101] + list(range(98, 0, -1)) + [0]
    assert len(runner.calls) == 2


def test_main_runs_refuses_to_evaluate_partial_history():
    full_page = {
        "total_count": 10**6,
        "workflow_runs": [run(BUILT_SHA, run_id=index) for index in range(100)],
    }
    import json as json_module

    class FakeRunner:
        def run(self, args, *, check=True):
            return MODULE.CommandResult(json_module.dumps(full_page))

    client = MODULE.GitHubClient(FakeRunner(), "timothystewart6/vllm-gb10")
    expect_error(
        lambda: client.main_runs(),
        "page cap",
    )


def test_changed_build_files_filters_by_parsed_patterns():
    class FakeRunner:
        def run(self, args, *, check=True):
            assert args[:3] == ["git", "diff", "--name-only"]
            return MODULE.CommandResult(
                "\n".join(
                    INCIDENT_CHANGED_FILES + ["README.md", "docs/guide.md"]
                )
                + "\n"
            )

    files = MODULE.changed_build_files(
        FakeRunner(),
        BUILT_SHA,
        HEAD_SHA,
        ["versions.env", "locks/**", "Dockerfile", "scripts/build-args.sh"],
    )
    assert files == INCIDENT_CHANGED_FILES


def test_workflow_contract_is_hosted_scoped_and_recovery_wired():
    workflow = (
        ROOT / ".github" / "workflows" / "check-build-freshness.yaml"
    ).read_text(encoding="utf-8")
    triggers = workflow.split("\npermissions:", 1)[0]

    # Scheduled and manual triggers only. The guard must never run for
    # pull request or arbitrary push events.
    assert "schedule:" in triggers
    assert "cron:" in triggers
    assert "workflow_dispatch:" in triggers
    assert "\n  pull_request:" not in triggers
    assert "\n  pull_request_target:" not in triggers
    assert "\n  push:" not in triggers
    assert "workflow_run:" not in triggers

    # Hosted runner only, never the persistent Spark runner.
    assert "runs-on: ubuntu-latest" in workflow
    assert "self-hosted" not in workflow
    assert "gb10" not in workflow
    assert "timeout-minutes:" in workflow

    # Least privilege: read contents, write actions (to dispatch the
    # trusted build). No other permissions, no extra secrets.
    permissions = workflow.split("\npermissions:", 1)[1].split(
        "\nconcurrency:", 1
    )[0]
    assert "contents: read" in permissions
    assert "actions: write" in permissions
    assert "contents: write" not in permissions
    assert "packages: write" not in permissions
    assert "id-token: write" not in permissions
    assert "secrets.RELEASE_MONITOR_PAT" not in workflow
    assert "secrets.DOCKERHUB_TOKEN" not in workflow

    # Trusted entry point consistent with the other trusted workflows.
    assert "WORKFLOW_REF: ${{ github.ref }}" in workflow
    assert '"refs/heads/main"' in workflow
    assert "Refusing to run" in workflow
    assert "ref: ${{ github.sha }}" in workflow
    assert "persist-credentials: false" in workflow
    assert "fetch-depth: 0" in workflow

    # The guard logic lives in reviewed, unit-testable code.
    assert "python3 scripts/check-build-freshness.py" in workflow
    assert "GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}" in workflow


def test_build_workflow_still_exposes_the_dispatch_recovery_path():
    # The freshness guard recovers missed builds through build-image.yaml's
    # existing workflow_dispatch entry point. If that trigger is removed,
    # recovery silently breaks.
    workflow = (ROOT / ".github" / "workflows" / "build-image.yaml").read_text(
        encoding="utf-8"
    )
    triggers = workflow.split("\nconcurrency:", 1)[0]
    assert "workflow_dispatch:" in triggers
    assert "push:" in triggers


def test_script_is_executable_and_compiles():
    import stat

    mode = MODULE_PATH.stat().st_mode
    assert mode & stat.S_IXUSR, "check-build-freshness.py must be executable"


def main():
    tests = [
        test_workflow_declares_paths_filter_the_guard_parses,
        test_path_matching_covers_filters_and_rejects_lookalikes,
        test_incident_state_is_detected_as_stale_and_recovered,
        test_fresh_when_head_matches_the_successful_build,
        test_fresh_when_a_newer_successful_run_exists_for_head_even_if_not_latest,
        test_fresh_when_drift_since_last_build_is_not_build_relevant,
        test_wait_when_a_build_for_head_is_already_in_progress,
        test_failed_attempt_on_head_reports_stale_without_dispatch,
        test_missing_successful_build_dispatches_a_bootstrap_build,
        test_failed_bootstrap_attempt_reports_stale_without_dispatch,
        test_decide_fails_closed_on_malformed_inputs,
        test_context_requires_main_ref_and_valid_environment,
        test_run_page_validation_rejects_unexpected_shapes,
        test_main_runs_walks_pages_and_filters_to_main,
        test_main_runs_refuses_to_evaluate_partial_history,
        test_changed_build_files_filters_by_parsed_patterns,
        test_workflow_contract_is_hosted_scoped_and_recovery_wired,
        test_build_workflow_still_exposes_the_dispatch_recovery_path,
        test_script_is_executable_and_compiles,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print(f"All {len(tests)} build freshness tests passed!")


if __name__ == "__main__":
    main()

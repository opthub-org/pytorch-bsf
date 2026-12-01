"""Tests for exact-head CI repair and its Dependabot handoff."""

import copy
import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from tools import ci_repair as repair
from tools import dependabot_merge as dependabot
from tools import security_automation as security

BASE = "a" * 40
HEAD = "b" * 40
FIXED = "c" * 40
REPO = repair.REPOSITORY


def pull(author="copilot-swe-agent[bot]", head=HEAD):
    return {
        "number": 42,
        "state": "open",
        "draft": False,
        "labels": [],
        "user": {"login": author},
        "head": {"ref": "agent/repair-test", "sha": head, "repo": {"full_name": REPO}},
        "base": {"ref": "master", "sha": BASE},
    }


def state_for(**fields):
    return {"pr": 42, "original": HEAD, "repairs": [], "attempted": HEAD, "run": 17, **fields}


def comment(state, author=security.BOT):
    return {
        "id": 10,
        "user": {"login": author},
        "body": f"{dependabot.CI_REPAIR_MARKER}\nStatus\n\n<!-- {json.dumps(state)} -->",
    }


def run_row(attempt=1, conclusion="failure"):
    return {
        "id": 123,
        "run_attempt": attempt,
        "status": "completed",
        "conclusion": conclusion,
        "path": ".github/workflows/python-package.yml@agent/repair-test",
        "event": "pull_request",
        "head_sha": HEAD,
        "head_branch": "agent/repair-test",
        "head_repository": {"full_name": REPO},
    }


class EnrollmentTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(repo=REPO)
        self.api.pages.return_value = []
        self.api.get.return_value = {"permission": "write"}

    def test_enrolls_known_agent_or_labeled_maintainer(self):
        self.assertTrue(repair.enabled_pr(self.api, pull(), []))
        pr = pull("maintainer")
        self.assertFalse(repair.enabled_pr(self.api, pr, []))
        pr["labels"] = [{"name": repair.LABEL}]
        self.assertTrue(repair.enabled_pr(self.api, pr, []))
        self.api.get.return_value = {"permission": "read"}
        self.assertFalse(repair.enabled_pr(self.api, pr, []))

    def test_rejects_fork_draft_and_paused_pr(self):
        pr = pull()
        for update in ({"draft": True}, {"labels": [{"name": repair.PAUSE_LABEL}]}, {"state": "closed"}):
            with self.subTest(update=update):
                self.assertFalse(repair.enabled_pr(self.api, {**pr, **update}, []))
        pr["head"]["repo"]["full_name"] = "somebody/pytorch-bsf"
        self.assertFalse(repair.enabled_pr(self.api, pr, []))

    def test_respects_dependabot_pause_and_hold(self):
        pr = pull(dependabot.AUTHOR)
        with patch.dict(repair.os.environ, {"DEPENDABOT_MERGE_ENABLED": "false"}):
            self.assertFalse(repair.enabled_pr(self.api, pr, []))
        with patch.object(dependabot, "active_hold", return_value=object()):
            self.assertFalse(repair.enabled_pr(self.api, pr, []))


class FailureTests(unittest.TestCase):
    def test_log_excerpt_keeps_the_failure_before_long_cleanup(self):
        failure = b"##[error]Loaded a configuration file for the wrong CodeQL version\n"
        cleanup = b"Cleaning up stale files at the end of the job\n" * 800
        excerpt = repair.diagnostic_excerpt(BytesIO(failure + cleanup))
        self.assertIn(failure.decode(), excerpt)
        self.assertLessEqual(len(excerpt), repair.MAX_LOG_BYTES)

    def test_selects_only_latest_workflow_for_exact_head_branch_and_repo(self):
        api = Mock(repo=REPO)
        newer = {**run_row(2), "id": 124}
        api.pages.return_value = [
            run_row(),
            newer,
            {**newer, "id": 125, "head_sha": FIXED},
            {**newer, "id": 126, "head_branch": "other"},
            {**newer, "id": 127, "head_repository": {"full_name": "fork/repo"}},
            {**newer, "id": 128, "path": ".github/workflows/ci-repair.yml"},
        ]
        self.assertEqual(repair.latest_runs(api, pull()), {"python-package.yml": newer})

    def test_first_failure_is_retried_before_reading_logs(self):
        api = Mock()
        with patch.object(repair, "failure_details") as details:
            self.assertEqual(repair.failure_after_retry(api, pull(), {"python-package.yml": run_row()}), [])
        api.write.assert_called_once_with("actions/runs/123/rerun-failed-jobs", {})
        details.assert_not_called()

    def test_persistent_failure_collects_only_failing_jobs_from_the_same_attempt(self):
        api = Mock()
        api.pages.return_value = [
            {"id": 21, "conclusion": "success", "name": "success"},
            {"id": 22, "conclusion": "failure", "name": "lowest"},
        ]
        with patch.object(repair, "job_log", return_value="AssertionError"):
            evidence = repair.failure_after_retry(api, pull(), {"python-package.yml": run_row(2)})
        self.assertEqual(evidence, [{"job": "lowest", "conclusion": "failure", "log": "AssertionError"}])
        api.pages.assert_called_once_with("actions/runs/123/attempts/2/jobs", "jobs")
        api.write.assert_not_called()

    def test_persistent_timeout_enters_repair(self):
        api = Mock()
        api.pages.return_value = [{"id": 22, "conclusion": "timed_out", "name": "lowest"}]
        with patch.object(repair, "job_log", return_value="The job exceeded its time limit"):
            evidence = repair.failure_after_retry(api, pull(), {"python-package.yml": run_row(2, "timed_out")})
        self.assertEqual(evidence, [{"job": "lowest", "conclusion": "timed_out", "log": "The job exceeded its time limit"}])
        api.write.assert_not_called()

    def test_coverage_status_must_be_from_codecov(self):
        api = Mock()
        status: security.Json = {"context": "codecov/patch", "state": "failure", "description": "new lines uncovered"}
        api.pages.return_value = [status]
        runs = {name: run_row(1, "success") for name in security.WORKFLOWS}
        self.assertEqual(repair.failure_after_retry(api, pull(), runs), [])
        status["creator"] = {"login": "codecov[bot]"}
        self.assertEqual(repair.failure_after_retry(api, pull(), runs)[0]["job"], "codecov/patch")


class ReceiptTests(unittest.TestCase):
    def test_accepts_only_published_suffix_and_actual_head(self):
        pr = pull(dependabot.AUTHOR, FIXED)
        commits = [{"sha": HEAD}, {"sha": FIXED}]
        state = state_for(repairs=[FIXED])
        self.assertEqual(dependabot.original_dependabot_commits(pr, commits, state), commits[:1])
        for unsafe in ({**state, "pr": 43}, {**state, "original": BASE}, {**state, "repairs": [BASE, FIXED]}):
            self.assertIs(dependabot.original_dependabot_commits(pr, commits, unsafe), commits)
        pr["head"]["sha"] = "d" * 40
        self.assertIs(dependabot.original_dependabot_commits(pr, commits, state), commits)

    def test_contributor_comments_cannot_attest_a_repair(self):
        state = state_for(repairs=[FIXED])
        self.assertEqual(dependabot.ci_repair_state([comment(state, "maintainer")]), {})
        self.assertEqual(dependabot.ci_repair_state([comment(state)]), state)

    def test_recovery_requires_same_parent_tree_and_signed_actions_actor(self):
        api = Mock()
        pr = pull(head=FIXED)
        state = state_for(publishing_tree="e" * 40)
        api.get.return_value = {
            "author": {"login": "contributor"},
            "commit": {"verification": {"verified": True}, "tree": {"sha": state["publishing_tree"]}},
            "parents": [{"sha": HEAD}],
        }
        repair.recover_publication(api, pr, state, [comment(state)])
        api.write.assert_not_called()
        api.get.return_value["author"]["login"] = security.BOT
        repair.recover_publication(api, pr, state, [comment(state)])
        self.assertEqual(state["repairs"], [FIXED])
        self.assertNotIn("publishing_tree", state)

    def test_moved_branch_does_not_dispatch_candidate_workflows(self):
        pr = pull(head=FIXED)
        state = state_for(repairs=[FIXED])
        api = Mock()
        api.get.return_value = {"object": {"sha": HEAD}}
        repair.dispatch_missing(api, pr, state, [], {})
        api.write.assert_not_called()


class PatchTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        security.git(self.root, "init", "-q")
        security.git(self.root, "config", "user.name", "CI repair tests")
        security.git(self.root, "config", "user.email", "ci@example.invalid")
        # The repair workers run on Linux with LF files. Do not inherit the
        # Windows runner's checkout conversion in the temporary repository.
        security.git(self.root, "config", "core.autocrlf", "false")
        package = self.root / "torch_bsf"
        package.mkdir()
        self.source = package / "sample.py"
        self.source.write_bytes(b"value = 1\n")
        security.git(self.root, "add", "--all")
        security.git(self.root, "commit", "-qm", "baseline")
        self.head = security.git(self.root, "rev-parse", "HEAD").decode().strip()

    def test_regular_source_patch_and_reconstructed_tree_match(self):
        self.source.write_bytes(b"value = 2\n")
        paths, data = repair.validate_patch(self.root, self.head)
        self.assertEqual(paths, ["torch_bsf/sample.py"])
        rebuilt = security.candidate_tree(self.root, self.head, paths)
        security.git(self.root, "restore", "--", "torch_bsf/sample.py")
        patch_path = self.root / "repair.patch"
        patch_path.write_bytes(data)
        security.git(self.root, "apply", "--index", "--", str(patch_path))
        self.assertEqual(repair.validate_patch(self.root, self.head), (paths, data))
        self.assertEqual(security.candidate_tree(self.root, self.head, paths), rebuilt)

    def test_rejects_changes_to_workflows_manifest_and_test_collection(self):
        for path in (".github/workflows/ci.yml", "pyproject.toml", "tests/conftest.py"):
            with self.subTest(path=path):
                target = self.root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x = 1\n")
                security.git(self.root, "add", "--", path)
                with self.assertRaises(ValueError):
                    repair.validate_patch(self.root, self.head)
                security.git(self.root, "reset", "-q", "--", path)
                target.unlink()

    def test_publish_uses_reviewed_tree_and_atomic_expected_head(self):
        self.source.write_bytes(b"value = 2\n")
        paths, data = repair.validate_patch(self.root, self.head)
        scanned = self.root / "scanned-tree"
        tree = security.candidate_tree(self.root, self.head, paths)
        scanned.write_text(tree, encoding="utf-8")
        pr = pull(head=self.head)
        api = Mock(repo=REPO)
        state = state_for(original=self.head, attempted=self.head)
        api.get.side_effect = lambda path: {
            "pulls/42": pr,
            "git/ref/heads/master": {"object": {"sha": BASE}},
            f"commits/{FIXED}": {
                "author": {"login": security.BOT},
                "commit": {"verification": {"verified": True}, "tree": {"sha": tree}},
                "parents": [{"sha": self.head}],
            },
        }[path]
        api.pages.side_effect = lambda path, *args: [comment(copy.deepcopy(state))] if path == "issues/42/comments" else []
        api.request.return_value = {"data": {"createCommitOnBranch": {"commit": {"oid": FIXED}}}}
        task = {"pr": 42, "head": self.head, "base": BASE, "branch": pr["head"]["ref"], "run": 17}
        verdict = {"approved": True, "findings": []}
        with patch.object(repair, "dispatch_missing") as dispatch:
            repair.publish(api, task, self.root, verdict, hashlib.sha256(data).hexdigest(), scanned)
        mutation = api.request.call_args.args[2]["variables"]["input"]
        self.assertEqual(mutation["expectedHeadOid"], self.head)
        self.assertEqual(mutation["fileChanges"]["additions"][0]["path"], "torch_bsf/sample.py")
        dispatch.assert_called_once()
        api.request.reset_mock()
        pr["head"]["sha"] = HEAD
        with self.assertRaisesRegex(ValueError, "reservation changed"):
            repair.publish(api, task, self.root, verdict, hashlib.sha256(data).hexdigest(), scanned)
        api.request.assert_not_called()

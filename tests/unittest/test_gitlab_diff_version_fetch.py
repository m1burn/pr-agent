from types import SimpleNamespace
from unittest.mock import Mock

from pr_agent.git_providers.gitlab_provider import GitLabProvider


def test_set_merge_request_does_not_list_diff_versions():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider._parse_merge_request_url = Mock(return_value=("group/repo", 42))

    list_diffs = Mock()
    mr = SimpleNamespace(diffs=SimpleNamespace(list=list_diffs))
    provider._get_merge_request = Mock(return_value=mr)

    provider._set_merge_request("https://gitlab.example/group/repo/-/merge_requests/42")

    assert provider.id_project == "group/repo"
    assert provider.id_mr == 42
    assert provider.mr is mr
    list_diffs.assert_not_called()


def test_get_relevant_diff_fetches_only_latest_diff_version():
    provider = GitLabProvider.__new__(GitLabProvider)

    latest_diff = SimpleNamespace(base_commit_sha="base", start_commit_sha="start", head_commit_sha="head")
    list_diffs = Mock(return_value=[latest_diff])
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=list_diffs))
    provider._get_merge_request_changes = Mock(return_value={
        "changes": [{"new_path": "src/app.py", "diff": "@@\n+hello"}],
        "diff_refs": {"base_sha": "base", "start_sha": "start", "head_sha": "head"},
    })
    provider._expand_submodule_changes = Mock(side_effect=lambda changes, diff_refs=None: changes)

    assert provider.get_relevant_diff("src/app.py", "hello") is latest_diff

    list_diffs.assert_called_once_with(page=1, per_page=1, get_all=False)


def _provider_at_refs(base, start, head):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.diff_files = []
    provider._diff_mr_refs = {"base_sha": base, "start_sha": start, "head_sha": head}
    return provider


def test_get_relevant_diff_uses_the_reviewed_version_from_history():
    latest = SimpleNamespace(base_commit_sha="new-base", start_commit_sha="new-start", head_commit_sha="new-head")
    reviewed = SimpleNamespace(base_commit_sha="base", start_commit_sha="start", head_commit_sha="head")
    provider = _provider_at_refs("base", "start", "head")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=Mock(side_effect=[[latest], [reviewed]])))

    assert provider.get_relevant_diff("app.py", "new") is reviewed


def test_get_relevant_diff_prefers_the_reviewed_version_when_the_target_moves():
    latest = SimpleNamespace(base_commit_sha="new-base", start_commit_sha="new-start", head_commit_sha="head")
    reviewed = SimpleNamespace(base_commit_sha="old-base", start_commit_sha="old-start", head_commit_sha="head")
    provider = _provider_at_refs("old-base", "old-start", "head")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=Mock(side_effect=[[latest], [reviewed]])))

    assert provider.get_relevant_diff("app.py", "new") is reviewed


def test_get_relevant_diff_returns_none_when_no_diff_version_matches():
    latest = SimpleNamespace(base_commit_sha="new-base", start_commit_sha="new-start", head_commit_sha="new-head")
    provider = _provider_at_refs("base", "start", "head")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=Mock(side_effect=[[latest], []])))

    assert provider.get_relevant_diff("app.py", "new") is None


def test_get_relevant_diff_uses_current_diff_when_only_target_head_changes():
    latest = SimpleNamespace(base_commit_sha="old-base", start_commit_sha="new-start", head_commit_sha="head")
    provider = _provider_at_refs("old-base", "old-start", "head")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=Mock(return_value=[latest])))

    assert provider.get_relevant_diff("app.py", "new") is latest


def test_get_relevant_diff_rejects_current_diff_when_merge_base_changes():
    latest = SimpleNamespace(base_commit_sha="new-base", start_commit_sha="new-start", head_commit_sha="head")
    provider = _provider_at_refs("old-base", "old-start", "head")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=Mock(return_value=[latest])))

    assert provider.get_relevant_diff("app.py", "new") is None

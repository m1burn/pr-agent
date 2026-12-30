import json
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import gitlab
import pytest
import requests
from jinja2 import Environment, StrictUndefined
from requests.adapters import BaseAdapter

from pr_agent.config_loader import get_settings
from pr_agent.git_providers.gitlab_provider import MAX_RELATED_MRS, MAX_RELATED_PATCH_CHARACTERS, GitLabProvider


class MergeRequestTransport(BaseAdapter):
    def __init__(self, merge_requests, status=200):
        super().__init__()
        self.merge_requests = merge_requests
        self.status = status
        self.requests = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        payload = self.merge_requests
        if request.url.split("?")[0].endswith("/diffs"):
            payload = [{"new_path": "web/app.yaml", "diff": "+people: {}" + "x" * MAX_RELATED_PATCH_CHARACTERS}]
        response = requests.Response()
        response.status_code = self.status
        response._content = json.dumps(payload).encode()
        response.headers["Content-Type"] = "application/json"
        response.request = request
        response.url = request.url
        return response

    def close(self):
        pass


class PaginatedMergeRequestTransport(MergeRequestTransport):
    def __init__(self, pages):
        super().__init__([])
        self.pages = pages

    def send(self, request, **kwargs):
        query = parse_qs(urlparse(request.url).query)
        page = int(query.get("page", ["1"])[0])
        is_diff_request = request.url.split("?")[0].endswith("/diffs")
        self.merge_requests = [] if is_diff_request else self.pages[page - 1]
        response = super().send(request, **kwargs)
        if not is_diff_request and page < len(self.pages):
            separator = "&" if "?" in request.url else "?"
            response.headers["Link"] = f'<{request.url}{separator}page={page + 1}>; rel="next"'
        return response


def make_provider(transport):
    session = requests.Session()
    session.mount("https://", transport)
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gl = gitlab.Gitlab("https://gitlab.example", session=session)
    provider.id_project = "group/repo"
    provider.id_mr = 7
    return provider


def test_returns_only_other_open_mrs_with_the_exact_key():
    transport = MergeRequestTransport([
        {"iid": 7, "title": "ABC-12: This MR"},
        {"iid": 8, "title": "ABC-12: Add the people key"},
        {"iid": 9, "title": "ABC-123: Another ticket"},
        {"iid": 10, "title": "ABC-12X: Another invalid key"},
    ])

    related = make_provider(transport).get_related_open_prs(["ABC-12"])

    assert related.startswith("!8: ABC-12: Add the people key\nFile: web/app.yaml\n+people: {}")
    assert [line for line in related.splitlines() if line.startswith("!")] == [
        "!8: ABC-12: Add the people key"
    ]
    assert len(related) < MAX_RELATED_PATCH_CHARACTERS + 100
    query = parse_qs(urlparse(transport.requests[0].url).query)
    assert (query["state"], query["search"], query["in"]) == (["opened"], ["ABC-12"], ["title"])


def test_searches_later_result_pages_for_the_exact_key():
    transport = PaginatedMergeRequestTransport([
        [{"iid": iid, "title": "ABC-123: Another ticket"} for iid in range(100, 120)],
        [{"iid": 8, "title": "ABC-12: Add the people key"}],
    ])

    related = make_provider(transport).get_related_open_prs(["ABC-12"])

    assert related.startswith("!8: ABC-12: Add the people key")
    assert len([request for request in transport.requests
                if request.url.split("?")[0].endswith("/merge_requests")]) == 2


def test_searches_all_ticket_keys_until_the_related_mr_limit():
    keys = ["ABC-1", "DEF-2", "GHI-3", "JKL-4"]
    transport = MergeRequestTransport([{"iid": 8, "title": "JKL-4: Add the people key"}])

    related = make_provider(transport).get_related_open_prs(keys)

    assert related.startswith("!8: JKL-4: Add the people key")
    searches = [parse_qs(urlparse(request.url).query)["search"]
                for request in transport.requests
                if request.url.split("?")[0].endswith("/merge_requests")]
    assert searches == [[key] for key in keys]


def test_limits_the_number_of_related_mrs():
    transport = MergeRequestTransport([{"iid": iid, "title": "ABC-12: Part"} for iid in range(20, 30)])

    make_provider(transport).get_related_open_prs(["ABC-12"])

    assert len(transport.requests) == 1 + MAX_RELATED_MRS


def test_makes_no_request_without_a_ticket_key():
    transport = MergeRequestTransport([])

    assert make_provider(transport).get_related_open_prs([]) == ""
    assert transport.requests == []


def test_a_failed_lookup_does_not_stop_the_review():
    with patch("pr_agent.git_providers.gitlab_provider.get_logger") as logger:
        assert make_provider(MergeRequestTransport({}, status=403)).get_related_open_prs(["ABC-12"]) == ""

    logger.return_value.warning.assert_called_once()


@pytest.mark.parametrize("related", ["", "!8: ABC-12: Add the people key"])
def test_prompt_shows_related_prs_only_when_there_are_some(related):
    prompt = get_settings().pr_review_prompt.user
    section = prompt[prompt.index("{%- if related_open_prs is defined"):prompt.index("{%- if previous_findings %}")]

    rendered = Environment(undefined=StrictUndefined).from_string(section).render(
        related_open_prs=related, related_open_prs_begin="BEGIN", related_open_prs_end="END")

    assert (f"BEGIN\n{related}\nEND" in rendered) is bool(related)
    assert bool(rendered.strip()) is bool(related)

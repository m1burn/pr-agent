"""Unit tests for the standalone GitLab polling server (transport layer).

The poller reuses the webhook server's helpers read-only
(_perform_commands_gitlab, is_bot_user) and needs no changes in
gitlab_webhook.py. These tests cover:
1. JSON state persistence (atomic write, corrupt-file tolerance)
2. Pure decision logic (MR transitions, note delivery, emoji dedup)
3. Payload probes feeding the webhook helpers (filters, bot detection)
4. Leader-lock behavior
5. Full poll-cycle integration with fake python-gitlab objects
6. Dispatch to PRAgent (auto-commands, command comments, eyes notify)

No real GitLab API access or FastAPI server is required.
"""

import asyncio
import errno
import os
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from gitlab.exceptions import GitlabGetError
from starlette_context import context

from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.utils import decode_user_text_args, encode_user_text_arg
from pr_agent.config_loader import get_settings
from pr_agent.servers import gitlab_polling as gp
from pr_agent.servers.gitlab_webhook import handle_ask_line, is_bot_user, should_process_pr_logic
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

BOT_ID = 999
PROJECT = "group/proj"
MR_URL = f"https://gitlab.example.com/{PROJECT}/-/merge_requests/7"
PAST = "2026-07-27T09:00:00.000Z"
# prepare_command() output of the default gitlab pr_commands profile (see
# pr_agent/servers/utils.py): the dispatcher hands PRAgent argv lists, not strings.
# /improve now runs /review, so upstream removed it from the default profile.
PR_COMMAND_BODIES = [
    ["/describe", "--pr_description.final_update_message=false"],
    ["/review"],
]
PUSH_COMMAND_BODIES = [["/describe"], ["/review"]]  # default gitlab.push_commands


# ---------------------------------------------------------------------------
# Fake python-gitlab objects
# ---------------------------------------------------------------------------

class FakeAwardEmojis:
    def __init__(self, names=()):
        self.awards = [
            SimpleNamespace(name=name, user={"id": BOT_ID}, id=i + 1)
            for i, name in enumerate(names)
        ]

    def list(self, get_all=True):
        return list(self.awards)

    def create(self, data):
        award = SimpleNamespace(name=data["name"], user={"id": BOT_ID}, id=len(self.awards) + 1)
        self.awards.append(award)
        return award

    def names(self):
        return {a.name for a in self.awards}


class FakeNote:
    def __init__(self, note_id, body, created_at, author=None, note_type=None, position=None, emojis=()):
        self.id = note_id
        self.body = body
        self.created_at = created_at
        self.type = note_type
        self.position = position
        self.discussion_id = "disc-1"
        self.author = author or {"username": "alice", "name": "Alice", "id": 1}
        self.awardemojis = FakeAwardEmojis(emojis)
        self.deleted = False

    def delete(self):
        self.deleted = True


class FakeNotesManager:
    def __init__(self, notes):
        self._notes = notes

    def list(self, **kwargs):
        # GitLab's Notes API excludes threaded DiscussionNote objects.
        notes = [note for note in self._notes if note.type != "DiscussionNote"]
        notes = sorted(notes, key=lambda note: note.created_at, reverse=True)
        if kwargs.get("get_all"):
            return notes
        return notes[:kwargs.get("per_page", 20)]

    def get(self, note_id, lazy=False):
        return next(note for note in self._notes if note.id == note_id)


class FakeDiscussionsManager:
    def __init__(self, mr):
        self.mr = mr

    @property
    def _notes(self):
        return self.mr.notes._notes

    @_notes.setter
    def _notes(self, notes):
        self.mr.notes._notes = notes

    def list(self, **kwargs):
        # The real API returns raw note dictionaries inside discussion objects.
        notes = [
            {
                key: value
                for key, value in vars(note).items()
                if key not in {"awardemojis", "deleted", "discussion_id"}
            }
            for note in dict.fromkeys(self._notes)
        ]
        return [SimpleNamespace(id="disc-1", attributes={"notes": notes})]


class FakeFlakyManager:
    def __init__(self, delegate, failures=1, message="temporary GitLab failure"):
        self.delegate = delegate
        self.failures = failures
        self.message = message
        self.calls = 0

    def list(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(self.message)
        return self.delegate.list(**kwargs)

    def create(self, data):
        return self.delegate.create(data)


class FakeMR:
    def __init__(self, iid, sha="sha1", draft=False, updated_at=PAST, notes=None, author=None,
                 user_notes_count=None):
        self.iid = iid
        self.sha = sha
        self.draft = draft
        self.work_in_progress = draft
        self.updated_at = updated_at
        self.web_url = f"https://gitlab.example.com/{PROJECT}/-/merge_requests/{iid}"
        self.title = f"MR {iid}"
        self.labels = []
        self.source_branch = "feature"
        self.target_branch = "main"
        self.author = author or {"username": "alice", "name": "Alice", "id": 1}
        self.user_notes_count = user_notes_count
        self.created_at = PAST
        self.notes = FakeNotesManager(notes or [])
        self.discussions = FakeDiscussionsManager(self)

    def _list_discussions(self, get_all=True, **kwargs):
        discussions = {}
        for note in self.notes._notes:
            discussion = discussions.setdefault(note.discussion_id, [])
            discussion.append({
                "id": note.id,
                "body": note.body,
                "created_at": note.created_at,
                "updated_at": getattr(note, "updated_at", None),
                "type": note.type,
                "position": note.position,
                "author": note.author,
                "confidential": getattr(note, "confidential", False),
                "internal": getattr(note, "internal", False),
            })
        return [SimpleNamespace(id=discussion_id, attributes={"notes": notes})
                for discussion_id, notes in discussions.items()]


class FakeMRManager:
    def __init__(self, mrs):
        self._mrs = {m.iid: m for m in mrs}

    def list(self, state="opened", get_all=True):
        return list(self._mrs.values())

    def get(self, iid):
        try:
            return self._mrs[iid]
        except KeyError:
            raise GitlabGetError(response_code=404) from None


class FakeProject:
    def __init__(self, mrs):
        self.mergerequests = FakeMRManager(mrs)


class FakeGitlab:
    def __init__(self, projects):
        self.projects = SimpleNamespace(get=lambda path: projects[path])
        self.user = SimpleNamespace(id=BOT_ID)


def _future_iso(seconds=5):
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()


def _make_agent(side_effect=None, acknowledge=True):
    agent = SimpleNamespace()
    responder = AsyncMock(side_effect=side_effect) if side_effect is not None else AsyncMock(return_value=True)

    async def handle_request(*args, **kwargs):
        if acknowledge and kwargs.get("notify"):
            kwargs["notify"]()
        return await responder(*args, **kwargs)

    agent.handle_request = AsyncMock(side_effect=handle_request)
    return agent


async def _run_cycle(gl, data_dir, retry_budget=None, agent=None, max_retries=2,
                     provider=None, now=None, eyes_result=1):
    """Run one poll cycle against fakes, returning the PRAgent mock."""
    agent = agent or _make_agent()
    provider = provider or SimpleNamespace(
        add_eyes_reaction=lambda comment_id: eyes_result, react_to_outcome=lambda *args: None
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gp, "PRAgent", lambda: agent)
        mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
        mp.setattr(gp, "apply_repo_settings", lambda api_url: None)
        # _perform_commands_gitlab resolves apply_repo_settings in its own module
        mp.setattr("pr_agent.servers.gitlab_webhook.apply_repo_settings", lambda api_url: None)
        await gp._poll_project(gl, PROJECT, str(data_dir), BOT_ID,
                               retry_budget if retry_budget is not None else {},
                               max_retries, now=now)
    return agent


async def _initial_cycle(data_dir, *mrs, project=None):
    project = project or FakeProject(list(mrs))
    gl = FakeGitlab({PROJECT: project})
    await _run_cycle(gl, data_dir)
    return gl


async def _dispatch_command(agent, note):
    provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gp, "PRAgent", lambda: agent)
        mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
        return await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)


async def _retryable_comment_cycle(data_dir):
    note = FakeNote(1, "/review", PAST)
    mr = FakeMR(7, notes=[note])
    gl = await _initial_cycle(data_dir, mr)
    note.created_at = _future_iso()
    mr.updated_at = _future_iso()
    return note, mr, gl, {}


def _dispatched_bodies(agent):
    return [call.args[1] for call in agent.handle_request.await_args_list]


# ---------------------------------------------------------------------------
# 1. JSON state helpers
# ---------------------------------------------------------------------------

class TestJsonState:
    def test_load_missing_file_returns_empty(self, tmp_path):
        assert gp._load_json_state(str(tmp_path / "missing.json")) == {}

    def test_read_io_error_does_not_look_like_empty_state(self, monkeypatch):
        def fail_open(*args, **kwargs):
            raise OSError("transient read failure")

        monkeypatch.setattr("builtins.open", fail_open)
        with pytest.raises(OSError, match="transient read failure"):
            gp._load_json_state("project.state.json")

    def test_roundtrip(self, tmp_path):
        path = str(tmp_path / "sub" / "state.json")
        gp._save_json_state(path, {"a": 1, "b": {"c": "d"}})
        assert gp._load_json_state(path) == {"a": 1, "b": {"c": "d"}}

    def test_corrupt_file_returns_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{not json")
        assert gp._load_json_state(str(path)) == {}

    def test_invalid_utf8_returns_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_bytes(b"\xff")
        assert gp._load_json_state(str(path)) == {}

    def test_non_dict_json_returns_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('["a", "b"]')
        assert gp._load_json_state(str(path)) == {}

    def test_no_tmp_file_left_after_save(self, tmp_path):
        path = str(tmp_path / "state.json")
        gp._save_json_state(path, {"x": 1})
        assert not os.path.exists(f"{path}.tmp")

    def test_save_overwrites(self, tmp_path):
        path = str(tmp_path / "state.json")
        gp._save_json_state(path, {"x": 1})
        gp._save_json_state(path, {"y": 2})
        assert gp._load_json_state(path) == {"y": 2}


# ---------------------------------------------------------------------------
# 2. Pure decision logic
# ---------------------------------------------------------------------------

class TestParseTs:
    def test_z_suffix(self):
        parsed = gp._parse_ts("2026-07-27T10:00:00.000Z")
        assert parsed is not None and parsed.tzinfo is not None

    def test_naive_gets_utc(self):
        assert gp._parse_ts("2026-07-27T10:00:00").tzinfo == UTC

    def test_garbage_returns_none(self):
        assert gp._parse_ts("not-a-date") is None
        assert gp._parse_ts(None) is None
        assert gp._parse_ts("") is None


class TestGitLabClock:
    def test_tracks_server_date_and_elapsed_time(self, monkeypatch):
        origin = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        clock = gp._GitLabClock()
        monkeypatch.setattr(gp.time, "monotonic", lambda: 100.0)
        clock.observe(SimpleNamespace(headers={"Date": format_datetime(origin, usegmt=True)}))

        monkeypatch.setattr(gp.time, "monotonic", lambda: 102.5)
        assert clock.now() == origin + timedelta(milliseconds=2500)


class TestPollingProjects:
    @pytest.fixture
    def restore(self):
        snapshot = snapshot_settings(["gitlab.polling_projects"])
        yield
        restore_settings(snapshot)

    def test_list_from_settings(self, restore):
        get_settings().set("gitlab.polling_projects", ["a/b", " c/d ", "a/b", "c/d"])
        assert gp._polling_projects() == ["a/b", "c/d"]

    def test_case_variants_of_same_project_are_deduplicated(self, restore):
        get_settings().set("gitlab.polling_projects", ["Group/Proj", "other/proj", "GROUP/PROJ"])
        assert gp._polling_projects() == ["Group/Proj", "other/proj"]

    def test_string_value_coerced_to_list(self, restore):
        get_settings().set("gitlab.polling_projects", "a/b")
        assert gp._polling_projects() == ["a/b"]

    def test_empty_when_unset(self, restore):
        get_settings().set("gitlab.polling_projects", [])
        assert gp._polling_projects() == []




class TestDecideMrEvent:
    def _entry(self, sha="sha1", draft=False):
        return {"sha": sha, "draft": draft, "updated_at": PAST}

    def test_first_cycle_freeze_records_without_event(self):
        assert gp._decide_mr_event(None, self._entry(), initialized=False) is None

    def test_new_mr_fires_open(self):
        assert gp._decide_mr_event(None, self._entry(), initialized=True) == "open"
        assert gp._decide_mr_event(None, self._entry(), bot=False, initialized=True) == "open"

    def test_new_draft_mr_reaches_the_shared_draft_gate(self):
        assert gp._decide_mr_event(None, self._entry(draft=True), bot=False, initialized=True) == "open"

    def test_new_draft_mr_belongs_to_dispatcher_draft_policy(self):
        assert gp._decide_mr_event(None, self._entry(draft=True), initialized=True) == "open"

    def test_new_mr_without_sha_defers_open(self):
        assert gp._decide_mr_event(None, self._entry(sha=None), initialized=True) is None

    def test_same_sha_fires_nothing(self):
        prev = self._entry()
        assert gp._decide_mr_event(prev, self._entry(), initialized=True) is None

    def test_sha_change_fires_push(self):
        prev = self._entry(sha="sha1")
        assert gp._decide_mr_event(prev, self._entry(sha="sha2"), initialized=True) == "push"

    def test_draft_to_ready_fires_draft_ready(self):
        prev = self._entry(draft=True)
        assert gp._decide_mr_event(prev, self._entry(sha="sha2"), initialized=True) == "draft_ready"

    def test_still_draft_fires_nothing(self):
        prev = self._entry(draft=True)
        assert gp._decide_mr_event(prev, self._entry(draft=True), initialized=True) is None

    def test_resolved_sha_after_unknown_is_not_a_push(self):
        prev = self._entry(sha=None)
        assert gp._decide_mr_event(prev, self._entry(sha="sha1"), initialized=True) is None


class TestShouldDeliverNote:
    cursor = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
    at_cursor = cursor
    after_cursor = datetime(2026, 7, 27, 10, 1, tzinfo=UTC)

    def test_plain_comment_skipped(self):
        assert gp._should_deliver_note("hello", self.after_cursor, set(), self.cursor, None) is False

    def test_old_command_skipped(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, set(), self.cursor, None) is False

    def test_fresh_command_delivered(self):
        assert gp._should_deliver_note("/review", self.after_cursor, set(), self.cursor, None) is True

    def test_command_at_cursor_delivered(self):
        assert gp._should_deliver_note("/review", self.at_cursor, set(), self.cursor, None) is True

    def test_old_failed_command_with_budget_retried(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, {"eyes"}, self.cursor, 1) is True

    def test_old_tracked_command_requeued_after_eyes_removed(self):
        old = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        assert gp._should_deliver_note("/review", old, set(), self.cursor, 0, tracked=True) is True

    def test_exhausted_unacknowledged_command_is_not_retried(self):
        assert gp._should_deliver_note(
            "/review", self.at_cursor, set(), self.cursor, gp._RETRY_WITHOUT_EYES, tracked=True
        ) is False

    def test_done_emoji_skipped(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"white_check_mark"}, self.cursor, 5) is False

    def test_eyes_with_budget_retried(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"eyes"}, self.cursor, 1) is True

    def test_eyes_without_budget_skipped(self):
        assert gp._should_deliver_note("/review", self.after_cursor, {"eyes"}, self.cursor, 0) is False

    def test_done_beats_eyes(self):
        assert gp._should_deliver_note("/review", self.after_cursor,
                                       {"eyes", "white_check_mark"}, self.cursor, 5) is False

    def test_missing_created_at_skipped(self):
        assert gp._should_deliver_note("/review", None, set(), self.cursor, None) is False


class TestOwnEmojiNames:
    def test_only_our_users_emojis_collected(self):
        note = FakeNote(1, "/review", PAST, emojis=["eyes"])
        note.awardemojis.awards.append(SimpleNamespace(name="rocket", user={"id": 42}, id=99))
        assert gp._own_emoji_names(note, BOT_ID) == {"eyes"}

    def test_failure_is_not_treated_as_unmarked(self):
        note = FakeNote(1, "/review", PAST)
        note.awardemojis = SimpleNamespace(list=lambda **kw: 1 / 0)
        assert gp._own_emoji_names(note, BOT_ID) is None


class TestSlugAndPaths:
    def test_slug_encodes_slashes_unambiguously(self):
        assert gp._project_slug("group/sub/proj") == "group%2Fsub%2Fproj"
        assert gp._project_slug("group/foo_bar") != gp._project_slug("group/foo/bar")

    def test_state_path(self, tmp_path):
        assert gp._state_path(str(tmp_path), "group/sub/proj").endswith("group%2Fsub%2Fproj.state.json")

    def test_long_project_state_path_can_be_saved(self, tmp_path):
        project = "/".join([f"group-{index}-" + "x" * 90 for index in range(3)])
        path = gp._state_path(str(tmp_path), project)

        gp._save_json_state(path, {"initialized": True})

        assert gp._load_json_state(path) == {"initialized": True}

    def test_distinct_projects_do_not_share_a_state_path(self, tmp_path):
        assert gp._state_path(str(tmp_path), "group/sub_proj") != \
            gp._state_path(str(tmp_path), "group_sub/proj")


# ---------------------------------------------------------------------------
# 3. Payload probes feeding the webhook helpers
# ---------------------------------------------------------------------------

class TestPayloadProbes:
    @pytest.fixture
    def restore(self):
        keys = ["CONFIG.IGNORE_REPOSITORIES", "CONFIG.IGNORE_PR_AUTHORS",
                "CONFIG.IGNORE_PR_LABELS", "CONFIG.IGNORE_PR_TITLE", "gitlab.ignore_user_ids"]
        snapshot = snapshot_settings(keys)
        yield
        restore_settings(snapshot)

    def test_payload_shape(self):
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        attrs = data["object_attributes"]
        assert data["project"]["path_with_namespace"] == PROJECT
        assert attrs["iid"] == 7
        assert attrs["last_commit"] == {"id": "sha1"}
        assert data["user"]["name"] == "Alice"

    def test_bot_detected_through_probe(self, restore):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        assert gp._is_bot(FakeMR(7, author=bot_author)) is True
        assert gp._is_bot(FakeMR(7)) is False

    @pytest.mark.parametrize("factory", [FakeMR, FakeNote])
    def test_ignored_user_id_detected_through_probe(self, restore, factory):
        get_settings().set("gitlab.ignore_user_ids", [42])
        author = {"username": "alice", "name": "Alice", "id": 42}
        obj = factory(1, author=author) if factory is FakeMR else factory(1, "/review", PAST, author=author)
        assert gp._is_bot(obj) is True

    def test_is_bot_user_accepts_note_probe(self, restore):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        note = FakeNote(1, "/review", PAST, author=bot_author)
        assert gp._is_bot(note) is True
        assert gp._is_bot(FakeNote(1, "/review", PAST)) is False

    def test_ignored_user_id_detected_for_mrs_and_notes(self, restore):
        get_settings().set("gitlab.ignore_user_ids", [2])
        author = {"username": "alice", "name": "Alice", "id": 2}
        assert gp._is_bot(FakeMR(7, author=author)) is True
        assert gp._is_bot(FakeNote(1, "/review", PAST, author=author)) is True

    def test_payload_passes_default_filters(self, restore):
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is True

    def test_payload_drives_ignore_repo(self, restore):
        get_settings().set("CONFIG.IGNORE_REPOSITORIES", ["^group/.*"])
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is False

    def test_payload_drives_ignore_author(self, restore):
        get_settings().set("CONFIG.IGNORE_PR_AUTHORS", ["alice"])
        data = gp._build_mr_payload(FakeMR(7), PROJECT, "sha1")
        assert should_process_pr_logic(data) is False

    def test_payload_drives_ignore_label(self, restore):
        get_settings().set("CONFIG.IGNORE_PR_LABELS", ["wip"])
        mr = FakeMR(7)
        mr.labels = ["wip", "ui"]
        data = gp._build_mr_payload(mr, PROJECT, "sha1")
        assert data["object_attributes"]["labels"] == [{"title": "wip"}, {"title": "ui"}]
        assert should_process_pr_logic(data) is False

    def test_is_bot_user_directly(self, restore):
        assert is_bot_user({"user": {"name": "codiumai-bot"}}) is True
        assert is_bot_user({"user": {"name": "Alice"}}) is False


class TestAskLineBody:
    def _note(self, body="/ask what does this do?"):
        position = {
            "new_path": "src/main.py",
            "line_range": {"start": {"new_line": 3}, "end": {"new_line": 5}},
        }
        return FakeNote(11, body, PAST, note_type="DiffNote", position=position)

    def test_rewrite_through_shared_handler(self):
        note = self._note()
        note.discussion_id = "disc-42"
        body = gp._ask_diff_body(note.body, note, MR_URL)
        assert body == [
            "/ask_line",
            "--line_start=3",
            "--line_end=5",
            "--side=RIGHT",
            "--file_name=src/main.py",
            "--comment_id=disc-42",
            "--origin_comment_id=11",
            "what does this do?",
        ]

    def test_only_first_ask_token_replaced(self):
        note = self._note("/ask what does /ask_line do?")
        assert gp._ask_diff_body(note.body, note, MR_URL)[-1] == "what does /ask_line do?"

    def test_missing_position_returns_original(self):
        note = FakeNote(11, "/ask q", PAST)
        note.position = None
        assert gp._ask_diff_body(note.body, note, MR_URL) == "/ask q"

    def test_webhook_handle_ask_line_replace_once(self):
        """The webhook's own handle_ask_line no longer mangles '/ask' in prose."""
        data = {"object_attributes": {
            "position": {
                "new_path": "a.py",
                "line_range": {"start": {"new_line": 1}, "end": {"new_line": 2}},
            },
            "discussion_id": "d1",
        }}
        body = handle_ask_line("/ask what does /ask_line do?", data)
        assert body[-1] == "what does /ask_line do?"


# ---------------------------------------------------------------------------
# 4. Leader lock
# ---------------------------------------------------------------------------

class TestLeaderLock:
    def test_second_acquire_fails_until_released(self, tmp_path):
        lock_path = str(tmp_path / "poller.lock")
        first = gp._try_acquire_lock(lock_path)
        assert first is not None
        assert gp._try_acquire_lock(lock_path) is None
        first.close()
        third = None
        try:
            third = gp._try_acquire_lock(lock_path)
            assert third is not None
        finally:
            if third is not None:
                third.close()

    def test_lock_failure_does_not_look_like_contention(self, tmp_path, monkeypatch):
        def deny_lock(*args):
            raise OSError(errno.ENOLCK, "locking unavailable")

        monkeypatch.setattr(gp.fcntl, "flock", deny_lock)

        with pytest.raises(OSError, match="locking unavailable"):
            gp._try_acquire_lock(str(tmp_path / "poller.lock"))


# ---------------------------------------------------------------------------
# 5. Poll-cycle integration
# ---------------------------------------------------------------------------

class TestPollCycle:
    async def test_first_cycle_records_without_dispatching(self, tmp_path):
        note = FakeNote(1, "/review", PAST)  # predates the boot cursor
        gl = FakeGitlab({PROJECT: FakeProject([FakeMR(7, notes=[note])])})
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["initialized"] is True
        assert state["mrs"]["7"]["sha"] == "sha1"


    async def test_new_command_dispatched_and_checkmarked(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # first cycle: freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert agent.handle_request.await_args_list[0].args[0] == mr.web_url
        assert "white_check_mark" in note.awardemojis.names()
        assert note.deleted is False  # webhook parity: comments stay by default

    async def test_threaded_command_dispatched_from_discussions_api(self, tmp_path):
        note = FakeNote(1, "/ask why?", _future_iso(), note_type="DiscussionNote")
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/ask why? --comment_id=disc-1"]

    async def test_discussion_id_recovered_from_discussions_api(self, tmp_path):
        # The Notes API omits discussion_id; thread context is on the parent discussion.
        note = FakeNote(1, "/review", _future_iso())
        note.discussion_id = None
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        mr.discussions = SimpleNamespace(list=lambda **kwargs: [
            SimpleNamespace(id="disc-from-api", attributes={"notes": [{"id": note.id}]})
        ])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-from-api"]
    async def test_threaded_comment_dispatched_and_checkmarked(self, tmp_path):
        note = FakeNote(1, "/describe", PAST, note_type="DiscussionNote")
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/describe"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_processed_comment_not_redispatched(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent1 = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent1) == ["/review --comment_id=disc-1"]

        mr.updated_at = _future_iso(10)
        agent2 = await _run_cycle(gl, tmp_path)
        assert agent2.handle_request.await_count == 0  # checkmark dedupes

    async def test_custom_reaction_dedupes_previously_picked_comment(self, tmp_path):
        # reaction_on_start is configurable, so any existing bot award can be its pickup marker.
        note = FakeNote(1, "/review", _future_iso(), emojis=["rocket"])
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0

    async def test_done_emoji_as_start_reaction_does_not_cancel_retries(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        provider = SimpleNamespace(
            add_eyes_reaction=lambda comment_id: note.awardemojis.create({"name": "white_check_mark"}),
            react_to_outcome=lambda *args: None,
        )
        agent = _make_agent(side_effect=[False, True])

        await _run_cycle(gl, tmp_path, agent=agent, provider=provider)
        await _run_cycle(gl, tmp_path, agent=agent, provider=provider)

        assert agent.handle_request.await_count == 2

    async def test_success_without_remote_markers_is_not_redelivered(self, tmp_path, monkeypatch):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent()
        # The notify provider in _run_cycle does not add a start reaction. Simulate a transient
        # failure adding the poller's completion marker as well.
        monkeypatch.setattr(gp, "_add_award", lambda note, name: False)

        await _run_cycle(gl, tmp_path, agent=agent)
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)

        assert agent.handle_request.await_count == 1

    async def test_success_is_not_requeued_when_outcome_reaction_raises(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        def fail_outcome_reaction(comment_id, succeeded):
            raise RuntimeError("reaction service unavailable")

        provider = SimpleNamespace(
            add_eyes_reaction=lambda comment_id: None,
            react_to_outcome=fail_outcome_reaction,
        )
        agent = _make_agent()
        await _run_cycle(gl, tmp_path, agent=agent, provider=provider)
        await _run_cycle(gl, tmp_path, agent=agent, provider=provider)

        assert agent.handle_request.await_count == 1

    async def test_success_is_checkpointed_before_completion_marker(self, tmp_path, monkeypatch):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent()

        def interrupt_marker(note, name):
            raise asyncio.CancelledError

        monkeypatch.setattr(gp, "_add_award", interrupt_marker)
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)

        monkeypatch.undo()
        recovered_agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert agent.handle_request.await_count == 1
        assert recovered_agent.handle_request.await_count == 0

    async def test_unmarked_success_is_checkpointed_before_next_mr_scan(self, tmp_path, monkeypatch):
        first = FakeMR(7, updated_at=_future_iso(), notes=[FakeNote(1, "/review", _future_iso())])
        second = FakeMR(8, updated_at=_future_iso())
        gl = FakeGitlab({PROJECT: FakeProject([first, second])})
        monkeypatch.setattr(gp, "_add_award", lambda note, name: False)

        def cancel_second_scan(**kwargs):
            raise asyncio.CancelledError

        second.discussions = SimpleNamespace(list=cancel_second_scan)
        agent = _make_agent()
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)
        assert agent.handle_request.await_count == 1

        second.discussions = SimpleNamespace(list=second._list_discussions)
        recovered_agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert recovered_agent.handle_request.await_count == 0

    async def test_policy_skip_is_checkpointed_before_next_mr_scan(self, tmp_path):
        first_note = FakeNote(1, "/unknown", _future_iso())
        first = FakeMR(7, updated_at=_future_iso(), notes=[first_note])
        second = FakeMR(8, updated_at=_future_iso())
        gl = FakeGitlab({PROJECT: FakeProject([first, second])})
        agent = _make_agent(side_effect=[False], acknowledge=False)

        def cancel_second_scan(**kwargs):
            raise asyncio.CancelledError

        second.discussions = SimpleNamespace(list=cancel_second_scan)
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)
        assert agent.handle_request.await_count == 1

        second.discussions = SimpleNamespace(list=second._list_discussions)
        recovered_agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert recovered_agent.handle_request.await_count == 0

    async def test_failed_command_retried_then_checkmarked(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        assert retry_budget == {f"{PROJECT}:7:1": 2}
        assert "white_check_mark" not in note.awardemojis.names()

        mr.updated_at = _future_iso(10)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        assert agent.handle_request.await_count == 2
        assert retry_budget == {}
        assert "white_check_mark" in note.awardemojis.names()

    async def test_failed_command_retry_is_checkpointed_before_next_dispatch(self, tmp_path):
        failed = FakeNote(1, "/review", _future_iso(5))
        interrupted = FakeNote(2, "/describe", _future_iso(10))
        mr = FakeMR(7, updated_at=_future_iso(10), notes=[failed, interrupted])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        agent = _make_agent(side_effect=[False, asyncio.CancelledError()])
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)
        failed.awardemojis.create({"name": "eyes"})  # a started command leaves its pickup reaction behind

        recovered_agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1", "/describe"]

    async def test_interrupted_first_attempt_is_checkpointed_for_retry(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = _make_agent(side_effect=[asyncio.CancelledError(), True])

        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        note.awardemojis.create({"name": "eyes"})  # the real notify callback runs before interruption
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent)  # reload, as after a restart

        assert agent.handle_request.await_count == 2
        assert "white_check_mark" in note.awardemojis.names()

    async def test_interrupted_final_retry_resumes_with_eyes_present(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent(side_effect=[False, asyncio.CancelledError(), True])

        def add_eyes(comment_id):
            if "eyes" not in note.awardemojis.names():
                note.awardemojis.create({"name": "eyes"})

        provider = SimpleNamespace(add_eyes_reaction=add_eyes, react_to_outcome=lambda *args: None)
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, provider=provider, max_retries=1)
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, provider=provider, max_retries=1)

        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, provider=provider, max_retries=1)

        assert agent.handle_request.await_count == 3
        assert "white_check_mark" in note.awardemojis.names()

    async def test_interrupted_retry_without_marker_does_not_replenish_budget(self, tmp_path, monkeypatch):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent(side_effect=[False, asyncio.CancelledError(), False, True])
        real_add_award = gp._add_award
        monkeypatch.setattr(gp, "_add_award", lambda note, name: False)

        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=1)
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=1)

        # The interrupted retry had no remote marker, so its optimistic eyes state must not be
        # mistaken for an operator requeue that grants another full retry budget.
        monkeypatch.setattr(gp, "_add_award", real_add_award)
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=1)
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=1)

        assert agent.handle_request.await_count == 3

    async def test_interrupted_exhausted_attempt_can_be_manually_requeued_after_restart(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent(side_effect=[asyncio.CancelledError(), True])

        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=0)
        # The remote pickup marker can exist and be removed while the poller is down. Record this
        # after cancellation because the fake provider does not write reactions on the fake note.
        note.awardemojis.create({"name": "eyes"})
        note.awardemojis.awards.clear()
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=0)

        assert agent.handle_request.await_count == 2
        assert "white_check_mark" in note.awardemojis.names()

    async def test_failed_command_stops_after_configured_retries(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = _make_agent(side_effect=[False] * 5)

        for _ in range(5):
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=2)

        assert agent.handle_request.await_count == 3  # initial attempt + two retries

    async def test_deleted_failed_comment_clears_retry_state(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget,
                         agent=_make_agent(side_effect=[False]), max_retries=0)
        assert retry_budget == {f"{PROJECT}:7:1": 0}

        mr.notes = FakeNotesManager([])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget)

        assert retry_budget == {}
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["retry_budget"] == {}
        assert state["retry_eyes"] == {}

    async def test_exhausted_comment_requeues_after_restart_when_eyes_removed(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso(), emojis=["eyes"])
        note.updated_at = note.created_at
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_id = f"{PROJECT}:7:1"
        await _run_cycle(gl, tmp_path, retry_budget={retry_id: 0})

        # Award-emoji removal changes neither the note's nor the MR's timestamps.
        note.awardemojis.awards.clear()
        agent = await _run_cycle(gl, tmp_path, retry_budget={})  # a fresh retry map after restart

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_failure_without_start_reaction_can_be_manually_requeued(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        # The fake provider's notification does not award eyes, matching a disabled or failed start reaction.
        agent = _make_agent(side_effect=[False, True])

        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)
        assert note.awardemojis.names() == {"eyes"}

        note.awardemojis.awards.clear()
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)

        assert agent.handle_request.await_count == 2
        assert "white_check_mark" in note.awardemojis.names()

    async def test_exhausted_failure_without_start_reaction_adds_requeue_marker(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])

        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0, eyes_result=None
        )

        assert note.awardemojis.names() == {"eyes"}
        assert retry_budget == {f"{PROJECT}:7:1": 0}

        note.awardemojis.awards.clear()
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0, eyes_result=None
        )

        assert agent.handle_request.await_count == 2
        assert "white_check_mark" in note.awardemojis.names()

    async def test_failed_retry_with_unknown_eyes_does_not_requeue_itself(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        agent = _make_agent(side_effect=[False, True])
        original_list = note.awardemojis.list
        reads = 0

        def fail_post_dispatch_read(**kwargs):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise RuntimeError("temporary emoji read failure")
            return original_list(**kwargs)

        note.awardemojis.list = fail_post_dispatch_read

        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=0)
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=agent, max_retries=0)

        assert reads == 3
        assert agent.handle_request.await_count == 1

    async def test_retry_state_is_reconciled_after_failover(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        standby_retries = {}
        await _run_cycle(gl, tmp_path, retry_budget=standby_retries,
                         agent=_make_agent(side_effect=[False]))
        retry_id = f"{PROJECT}:7:1"
        assert standby_retries[retry_id] > 0

        # Another lock holder completes the retry and persists its own state. The
        # standby keeps its old in-memory map until it later becomes active again.
        await _run_cycle(gl, tmp_path, retry_budget={}, agent=_make_agent())
        assert gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))["retry_budget"] == {}

        recovered_agent = await _run_cycle(gl, tmp_path, retry_budget=standby_retries)

        assert recovered_agent.handle_request.await_count == 0
        assert standby_retries == {}

    async def test_failed_retry_restores_requeue_marker_after_emoji_read_recovers(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])
        original_list = note.awardemojis.list
        reads = 0

        def fail_post_dispatch_read(**kwargs):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise RuntimeError("temporary emoji read failure")
            return original_list(**kwargs)

        note.awardemojis.list = fail_post_dispatch_read
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)

        assert note.awardemojis.names() == {"eyes"}
        note.awardemojis.awards.clear()
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)

        assert agent.handle_request.await_count == 2
        assert "white_check_mark" in note.awardemojis.names()

    async def test_manual_requeue_survives_later_emoji_read_failure(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget)

        note = FakeNote(1, "/review", (current + timedelta(seconds=1)).isoformat())
        mr.notes = FakeNotesManager([note])
        mr.updated_at = note.created_at
        failed_agent = _make_agent(side_effect=[False])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=failed_agent, max_retries=0)
        note.awardemojis.create({"name": "eyes"})  # the real notify callback adds this during dispatch

        current += timedelta(seconds=2)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget)  # remember the eyes marker
        note.awardemojis.awards.clear()  # operator requeues the exhausted failure

        other = FakeNote(2, "/describe", (current + timedelta(seconds=1)).isoformat())
        mr.notes = FakeNotesManager([note, other])
        mr.updated_at = other.created_at
        original_list = other.awardemojis.list
        other.awardemojis.list = lambda **kwargs: 1 / 0
        current += timedelta(seconds=1)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget)

        # The later read failure aborts this MR's candidate pass. The requeued
        # comment must remain tracked so the next healthy scan can dispatch it.
        other.awardemojis.list = original_list
        current += timedelta(seconds=1)
        agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget)
        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1", "/describe"]

    async def test_older_pending_retry_survives_newer_comment_cursor(self, tmp_path):
        older = FakeNote(1, "/review", _future_iso(5))
        newer = FakeNote(2, "/describe", _future_iso(10))
        mr = FakeMR(7, updated_at=_future_iso(10), notes=[older, newer])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True, True])

        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 3
        assert agent.handle_request.await_args_list[-1].args[1] == "/review --comment_id=disc-1"

    async def test_policy_skipped_comment_is_not_retried_or_checkmarked(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=RequestOutcome.SKIPPED))

        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 1
        assert retry_budget == {}
        assert note.awardemojis.names() == set()

    async def test_undispatched_command_is_not_retried_or_checkmarked(self, tmp_path):
        note = FakeNote(1, "/unknown", _future_iso())
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        retry_budget = {}
        # PR-Agent does not call notify for an unknown command or invalid arguments.
        agent = _make_agent(side_effect=[False, False], acknowledge=False)

        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 1
        assert retry_budget == {}
        assert note.awardemojis.names() == set()

    async def test_newer_comment_does_not_cancel_pending_retry(self, tmp_path):
        failed = FakeNote(1, "/review", PAST)
        succeeded = FakeNote(2, "/describe", PAST)
        mr = FakeMR(7, notes=[failed, succeeded])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        failed.created_at = _future_iso(5)
        succeeded.created_at = _future_iso(10)
        mr.updated_at = _future_iso(10)
        retry_id = f"{PROJECT}:7:1"
        retry_budget = {}
        agent = _make_agent(side_effect=[False, True])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        failed.awardemojis.create({"name": "eyes"})
        assert retry_budget == {retry_id: 2}

        mr.updated_at = _future_iso(15)
        retry_agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent())
        assert _dispatched_bodies(retry_agent) == ["/review --comment_id=disc-1"]
        assert retry_budget == {}

    async def test_failed_command_retries_are_bounded(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        agent = _make_agent(side_effect=[False, False, False])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)
        note.awardemojis.create({"name": "eyes"})  # PRAgent's notify callback ran before the command failed.

        for seconds in (10, 15, 20):
            mr.updated_at = _future_iso(seconds)
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 3  # initial attempt plus two retries
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        assert "white_check_mark" not in note.awardemojis.names()

    async def test_failed_unacknowledged_command_retries_are_bounded(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        agent = _make_agent(side_effect=[False] * 4)
        for seconds in (5, 10, 15, 20):
            mr.updated_at = _future_iso(seconds)
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, eyes_result=None)

        assert agent.handle_request.await_count == 3  # initial attempt plus two retries
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        assert note.awardemojis.names() == {"eyes"}

    async def test_negative_retries_do_not_repeat_unacknowledged_failure(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        agent = _make_agent(side_effect=[False, False])
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=-2, eyes_result=None
        )
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        assert note.awardemojis.names() == {"eyes"}

        mr.updated_at = _future_iso(10)
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=-2, eyes_result=None
        )
        assert agent.handle_request.await_count == 1

    async def test_unacknowledged_exhaustion_does_not_retry_emoji_writes(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        create_calls = 0

        def reject_award(_data):
            nonlocal create_calls
            create_calls += 1
            raise RuntimeError("reactions disabled")

        note.awardemojis.create = reject_award
        agent = _make_agent(side_effect=[False])
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0, eyes_result=None
        )
        assert retry_budget == {f"{PROJECT}:7:1": gp._RETRY_WITHOUT_EYES}
        assert create_calls == 1

        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, eyes_result=None)

        assert agent.handle_request.await_count == 1
        assert create_calls == 1

    async def test_custom_start_reaction_does_not_retry_unavailable_eyes_writes(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        provider = SimpleNamespace(
            add_eyes_reaction=lambda comment_id: note.awardemojis.create({"name": "rocket"}).id,
            react_to_outcome=lambda *args: None,
        )
        award_calls = 0

        def reject_eyes(_note, name):
            nonlocal award_calls
            assert name == "eyes"
            award_calls += 1
            return False

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "_add_award", reject_eyes)
            mp.setitem(get_settings().config, "reaction_on_start", "rocket")
            agent = _make_agent(side_effect=[False])
            await _run_cycle(
                gl, tmp_path, retry_budget=retry_budget, agent=agent, provider=provider, max_retries=0
            )
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, provider=provider)

        assert retry_budget == {f"{PROJECT}:7:1": gp._RETRY_WITHOUT_EYES}
        assert award_calls == 1

    async def test_exhausted_comment_can_be_manually_requeued(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        retry_id = f"{PROJECT}:7:1"
        agent = _make_agent(side_effect=[False])
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent, max_retries=0)
        note.awardemojis.create({"name": "eyes"})
        assert retry_budget == {retry_id: 0}

        note.awardemojis.awards.clear()  # deleting eyes does not bump MR.updated_at
        agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget)
        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert retry_budget == {}
        assert "white_check_mark" in note.awardemojis.names()

    async def test_comment_burst_beyond_one_page_is_fully_dispatched(self, tmp_path):
        notes = [FakeNote(index, "/describe", PAST) for index in range(101)]
        mr = FakeMR(7, notes=notes)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        for index, note in enumerate(notes):
            note.created_at = _future_iso(index + 1)
        mr.updated_at = _future_iso(102)
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 101
        assert _dispatched_bodies(agent)[0] == "/describe"

    async def test_policy_skipped_comment_is_not_retried(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note], user_notes_count=1)
        gl = await _initial_cycle(tmp_path, mr)

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        mr.user_notes_count = 2
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=RequestOutcome.SKIPPED))
        retry_budget = {}
        for _ in range(2):
            await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=agent)

        assert agent.handle_request.await_count == 1
        assert retry_budget == {}
        assert note.awardemojis.names() == set()

    async def test_bot_comment_ignored(self, tmp_path):
        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        note = FakeNote(1, "/review", PAST, author=bot_author)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

    async def test_own_comment_ignored_without_a_bot_name_indicator(self, tmp_path):
        own_author = {"username": "automation", "name": "Automation", "id": BOT_ID}
        note = FakeNote(1, "/review", PAST, author=own_author)
        mr = FakeMR(7, notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0

    async def test_new_draft_mr_runs_pr_commands_when_draft_feedback_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            gl = await _initial_cycle(tmp_path)

            project = FakeProject([FakeMR(8, sha="shaX", draft=True)])
            gl.projects = SimpleNamespace(get=lambda path: project)
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_new_draft_mr_waits_for_sha_before_running_draft_feedback(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)  # freeze

            mr = FakeMR(8, sha=None, draft=True)
            project = FakeProject([mr])
            gl.projects = SimpleNamespace(get=lambda path: project)
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
            assert "8" not in gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))["mrs"]

            mr.sha = "shaX"
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_new_mr_with_temporarily_unknown_sha_opens_after_recovery(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze with no MRs

        mr = FakeMR(8, sha=None)
        project = FakeProject([mr])
        gl.projects = SimpleNamespace(get=lambda path: project)
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert "8" not in state["mrs"]

        mr.sha = "shaX"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_failed_mr_event_setup_is_retried(self, tmp_path, monkeypatch):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze

        project = FakeProject([FakeMR(8, sha="shaX")])
        gl.projects = SimpleNamespace(get=lambda path: project)
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        await _run_cycle(gl, tmp_path)
        entry = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))["mrs"]["8"]
        assert entry["pending_open"] is True

        await _run_cycle(gl, tmp_path)

        assert dispatch.await_count == 2

    async def test_failed_push_retains_its_previous_transition(self, tmp_path, monkeypatch):
        mr = FakeMR(7, sha="sha1")
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        await _run_cycle(gl, tmp_path)
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["mrs"]["7"]["sha"] == "sha1"

        await _run_cycle(gl, tmp_path)

        assert [call.args[0] for call in dispatch.await_args_list] == ["push", "push"]
        assert dispatch.await_args_list[1].args[3] == "sha2"

    async def test_push_revokes_auto_approval_even_when_push_commands_are_disabled(
        self, tmp_path, monkeypatch
    ):
        mr = FakeMR(7, sha="sha1")
        gl = await _initial_cycle(tmp_path, mr)
        events = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)  # handle_push_trigger defaults to false

        assert agent.handle_request.await_count == 0
        assert len(events) == 1
        attributes = events[0]["object_attributes"]
        assert attributes["action"] == "update"
        assert attributes["oldrev"] == "sha1"
        assert attributes["last_commit"] == {"id": "sha2"}

    async def test_retarget_revokes_approval_without_running_commands(self, tmp_path, monkeypatch):
        mr = FakeMR(7, sha="sha1")
        gl = await _initial_cycle(tmp_path, mr)
        events = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

        mr.target_branch = "release"
        mr.updated_at = _future_iso()
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0
        assert len(events) == 1
        assert events[0]["object_attributes"]["action"] == "update"
        assert events[0]["object_attributes"]["target_branch"] == "release"
        assert events[0]["changes"]["target_branch"] == {"previous": "main", "current": "release"}

    async def test_comment_filters_use_current_host_settings(self, tmp_path, monkeypatch):
        snapshot = snapshot_settings(["gitlab.ignore_user_ids"])
        try:
            # The startup snapshot ignored this author. The current Host source no longer does.
            get_settings().set("gitlab.ignore_user_ids", [1])
            monkeypatch.setattr(gp, "apply_host_settings",
                                lambda: get_settings().set("gitlab.ignore_user_ids", []))
            note = FakeNote(1, "/review", _future_iso())
            mr = FakeMR(7, notes=[note], updated_at=_future_iso())
            gl = FakeGitlab({PROJECT: FakeProject([mr])})

            agent = await _run_cycle(gl, tmp_path)

            assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        finally:
            restore_settings(snapshot)

    @pytest.mark.parametrize("attribute", ["confidential", "internal", "system"])
    async def test_non_user_command_ignored(self, tmp_path, attribute):
        note = FakeNote(1, "/review", _future_iso())
        setattr(note, attribute, True)
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0
        assert note.awardemojis.names() == set()

    async def test_push_on_draft_runs_commands_when_draft_feedback_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr", "gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, sha="sha1", draft=True)
            gl = await _initial_cycle(tmp_path, mr)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PUSH_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_new_mr_runs_pr_commands(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze with no MRs

        gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(8, sha="shaX")]))
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        for call in agent.handle_request.await_args_list:
            assert call.args[0].endswith("/merge_requests/8")

    @pytest.mark.parametrize("disabled", ["false", "FALSE"])
    async def test_push_skipped_when_string_trigger_is_false(self, tmp_path, disabled):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", disabled)
            mr = FakeMR(7, sha="sha1")
            gl = await _initial_cycle(tmp_path, mr)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_draft_ready_string_feedback_false_runs_pr_commands(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr", "gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", "false")
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, draft=True)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)

            mr.draft = False
            mr.work_in_progress = False
            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    @pytest.mark.parametrize("kind", ["open", "push"])
    async def test_failed_mr_event_dispatch_is_retried(self, tmp_path, monkeypatch, kind):
        mr = FakeMR(8, sha="sha1")
        project = FakeProject([mr] if kind == "push" else [])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze

        mr.sha = "shaX"
        if kind == "open":
            project.mergerequests = FakeMRManager([mr])
        dispatch = AsyncMock(side_effect=[RuntimeError("temporary dispatch failure"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        await _run_cycle(gl, tmp_path)
        await _run_cycle(gl, tmp_path)

        assert dispatch.await_count == 2
        assert [call.args[0] for call in dispatch.await_args_list] == [kind, kind]

    async def test_failed_mr_command_outcome_is_retried(self, tmp_path):
        project = FakeProject([])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze
        mr = FakeMR(8)
        project.mergerequests = FakeMRManager([mr])
        agent = _make_agent(side_effect=[False, False, True, True])

        await _run_cycle(gl, tmp_path, agent=agent)
        await _run_cycle(gl, tmp_path, agent=agent)
        await _run_cycle(gl, tmp_path, agent=agent)

        assert agent.handle_request.await_count == 4

    async def test_failed_mr_command_exception_is_retried(self, tmp_path):
        project = FakeProject([])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze
        project.mergerequests = FakeMRManager([FakeMR(8)])
        agent = _make_agent(side_effect=[RuntimeError("temporary command failure"), True, True, True])

        await _run_cycle(gl, tmp_path, agent=agent)
        await _run_cycle(gl, tmp_path, agent=agent)
        await _run_cycle(gl, tmp_path, agent=agent)

        assert agent.handle_request.await_count == 4

    async def test_mr_command_preparation_failure_is_retried(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.pr_commands"])
        try:
            get_settings().set(
                "gitlab.pr_commands", ['/review --pr_reviewer.extra_instructions="unterminated']
            )
            project = FakeProject([])
            gl = FakeGitlab({PROJECT: project})
            await _run_cycle(gl, tmp_path)  # freeze
            project.mergerequests = FakeMRManager([FakeMR(8)])
            agent = _make_agent()

            await _run_cycle(gl, tmp_path, agent=agent)
            assert agent.handle_request.await_count == 0

            get_settings().set("gitlab.pr_commands", ["/review"])
            await _run_cycle(gl, tmp_path, agent=agent)

            assert _dispatched_bodies(agent) == [["/review"]]
        finally:
            restore_settings(snapshot)

    async def test_bot_mr_push_revokes_approval_without_running_commands(self, tmp_path, monkeypatch):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", True)
            bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
            mr = FakeMR(9, author=bot_author)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)
            events = []
            monkeypatch.setattr(gp, "revoke_auto_approval_on_push", events.append)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
            assert len(events) == 1
            assert events[0]["object_attributes"]["oldrev"] == "sha1"
        finally:
            restore_settings(snapshot)

    async def test_successful_mr_event_is_checkpointed_before_next_mr_lookup(self, tmp_path, monkeypatch):
        existing = FakeMR(9)
        project = FakeProject([existing])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze

        first = FakeMR(7)
        second = FakeMR(8)
        project.mergerequests = FakeMRManager([first, second, existing])
        original_get_head_sha = gp._get_mr_head_sha

        def cancel_second_lookup(mr, project):
            if mr.iid == second.iid:
                raise asyncio.CancelledError
            return original_get_head_sha(mr, project)

        monkeypatch.setattr(gp, "_get_mr_head_sha", cancel_second_lookup)
        first_agent = _make_agent()
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path, agent=first_agent)
        assert {call.args[0] for call in first_agent.handle_request.await_args_list} == {first.web_url}

        monkeypatch.setattr(gp, "_get_mr_head_sha", original_get_head_sha)
        recovered_agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(recovered_agent) == PR_COMMAND_BODIES
        assert {call.args[0] for call in recovered_agent.handle_request.await_args_list} == {second.web_url}

    async def test_mr_event_is_retried_when_host_settings_are_unavailable(self, tmp_path, monkeypatch):
        project = FakeProject([])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze

        project.mergerequests = FakeMRManager([FakeMR(8)])
        preload = AsyncMock(side_effect=[False, True])
        monkeypatch.setattr(gp, "preload_host_settings_for_new_automatic_event", preload)

        agent = _make_agent()
        await _run_cycle(gl, tmp_path, agent=agent)
        assert agent.handle_request.await_count == 0

        await _run_cycle(gl, tmp_path, agent=agent)

        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        assert preload.await_count == 2

    async def test_duplicate_first_listing_does_not_review_an_omitted_existing_mr(self, tmp_path):
        first, omitted = FakeMR(7), FakeMR(8)
        project = FakeProject([])
        project.mergerequests = SimpleNamespace(
            list=lambda state, get_all: [first, first],
        )
        gl = FakeGitlab({PROJECT: project})

        await _run_cycle(gl, tmp_path)

        # A repeated item can mean offset pagination shifted and omitted another item. The clean
        # retry is still the first complete snapshot, not a new-MR event for the omitted MR.
        project.mergerequests = FakeMRManager([first, omitted])
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0

    async def test_changed_first_listing_does_not_review_an_omitted_existing_mr(self, tmp_path):
        first, omitted = FakeMR(7), FakeMR(8)
        project = FakeProject([])

        class RecoveringMRs:
            calls = 0

            def list(self, state, get_all):
                self.calls += 1
                # A deletion ahead of the next offset can omit an MR without repeating another one.
                return [first] if self.calls == 1 else [first, omitted]

        project.mergerequests = RecoveringMRs()
        gl = FakeGitlab({PROJECT: project})

        await _run_cycle(gl, tmp_path)
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0

    async def test_duplicate_mr_listing_defers_open_until_stable(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze with no MRs

        mr = FakeMR(8, sha="shaX")
        project = FakeProject([])
        project.mergerequests = SimpleNamespace(list=lambda state, get_all: [mr, mr])
        gl.projects = SimpleNamespace(get=lambda path: project)

        duplicate_agent = await _run_cycle(gl, tmp_path)
        assert duplicate_agent.handle_request.await_count == 0

        project.mergerequests = FakeMRManager([mr])
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_open_mr_omitted_from_one_listing_is_not_reopened(self, tmp_path):
        first, second = FakeMR(7), FakeMR(8)
        project = FakeProject([first, second])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)

        # A concurrent insertion can shift an open MR out of an offset-paginated listing.
        project.mergerequests = SimpleNamespace(
            list=lambda state, get_all: [first],
            get=lambda iid: {first.iid: first, second.iid: second}[iid],
        )
        await _run_cycle(gl, tmp_path)
        project.mergerequests = FakeMRManager([first, second])

        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0

    async def test_unstable_listing_does_not_consume_new_mr_comments(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        existing = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([existing])})
        await _run_cycle(gl, tmp_path)

        command = FakeNote(1, "/review", (current + timedelta(seconds=5)).isoformat())
        new_mr = FakeMR(8, notes=[command], updated_at=command.created_at)

        class RecoveringMRs:
            calls = 0

            def list(self, state, get_all):
                self.calls += 1
                # The first unstable snapshot omits the new MR before its command was seen.
                return [existing] if self.calls == 1 else [existing, new_mr]

        project = SimpleNamespace(mergerequests=RecoveringMRs())
        gl.projects = SimpleNamespace(get=lambda path: project)
        current += timedelta(seconds=10)
        await _run_cycle(gl, tmp_path)
        current += timedelta(seconds=10)
        agent = await _run_cycle(gl, tmp_path)

        assert "/review --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_new_mr_without_sha_stays_pending_until_resolved(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)  # freeze

        mr = FakeMR(8, sha=None)
        project = FakeProject([mr])
        gl.projects = SimpleNamespace(get=lambda path: project)
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

        mr.sha = "shaX"
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_new_mr_without_sha_preserves_earlier_commands(self, tmp_path):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)

        def now():
            return current

        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path, now=now)  # freeze

        command = FakeNote(1, "/review", (current + timedelta(seconds=5)).isoformat())
        mr = FakeMR(8, sha=None, notes=[command], updated_at=command.created_at)
        project = FakeProject([mr])
        gl.projects = SimpleNamespace(get=lambda path: project)
        current += timedelta(seconds=10)
        await _run_cycle(gl, tmp_path, now=now)

        mr.sha = "shaX"
        current += timedelta(seconds=10)
        agent = await _run_cycle(gl, tmp_path, now=now)

        assert "/review --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_push_runs_push_commands_when_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", True)
            mr = FakeMR(7, sha="sha1")
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)  # freeze

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PUSH_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    @pytest.mark.parametrize("setting", [False, "false"])
    async def test_push_skipped_when_trigger_disabled(self, tmp_path, setting):
        snapshot = snapshot_settings(["gitlab.handle_push_trigger"])
        try:
            get_settings().set("gitlab.handle_push_trigger", setting)
            mr = FakeMR(7, sha="sha1")
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)

            mr.sha = "sha2"
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    @pytest.mark.parametrize("bot_authored", [False, True])
    async def test_push_revokes_auto_approval_before_event_filters(self, tmp_path, bot_authored, monkeypatch):
        author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2} if bot_authored else None
        mr = FakeMR(7, sha="sha1", author=author)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        mr.sha = "sha2"
        mr.updated_at = _future_iso()
        revoked = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", revoked.append)
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == 0  # push_commands remain disabled
        assert len(revoked) == 1
        assert revoked[0]["object_attributes"]["oldrev"] == "sha1"

    async def test_retarget_revokes_auto_approval(self, tmp_path, monkeypatch):
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        mr.target_branch = "release"
        mr.updated_at = _future_iso()
        revoked = []
        monkeypatch.setattr(gp, "revoke_auto_approval_on_push", revoked.append)
        await _run_cycle(gl, tmp_path)

        assert len(revoked) == 1
        assert revoked[0]["changes"]["target_branch"] == {"previous": "main", "current": "release"}

    async def test_legacy_draft_title_is_honored_until_ready(self, tmp_path):
        project = FakeProject([])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)  # freeze

        mr = FakeMR(8)
        del mr.draft
        del mr.work_in_progress
        mr.title = "Draft: work"
        project.mergerequests = FakeMRManager([mr])
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

        mr.title = "work"
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_new_draft_runs_commands_when_draft_feedback_enabled(self, tmp_path):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", True)
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)  # freeze

            project = FakeProject([FakeMR(8, draft=True)])
            gl.projects = SimpleNamespace(get=lambda path: project)
            agent = await _run_cycle(gl, tmp_path)

            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    @pytest.mark.parametrize("setting", [False, "false"])
    async def test_draft_to_ready_runs_pr_commands(self, tmp_path, setting):
        snapshot = snapshot_settings(["gitlab.feedback_on_draft_pr"])
        try:
            get_settings().set("gitlab.feedback_on_draft_pr", setting)
            mr = FakeMR(7, draft=True)
            gl = FakeGitlab({PROJECT: FakeProject([mr])})
            await _run_cycle(gl, tmp_path)  # freeze: draft recorded

            mr.draft = False
            mr.work_in_progress = False
            mr.updated_at = _future_iso()
            agent = await _run_cycle(gl, tmp_path)
            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_closed_mr_pruned_and_reopen_refires(self, tmp_path):
        mr = FakeMR(7)
        project = FakeProject([mr])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)

        project.mergerequests = FakeMRManager([])  # MR closed
        await _run_cycle(gl, tmp_path)
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert state["mrs"] == {}

        project.mergerequests = FakeMRManager([FakeMR(7, sha="sha9")])  # reopened
        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == PR_COMMAND_BODIES

    async def test_bot_mr_recorded_without_commands(self, tmp_path):
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)

        bot_author = {"username": "codiumai-bot", "name": "codiumai-bot", "id": 2}
        gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(9, author=bot_author)]))
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0
        state = gp._load_json_state(gp._state_path(str(tmp_path), PROJECT))
        assert "9" in state["mrs"]

    async def test_mr_filters_use_current_host_settings(self, tmp_path, monkeypatch):
        snapshot = snapshot_settings(["gitlab.ignore_user_ids"])
        try:
            # The startup snapshot ignored this author. The current Host source no longer does.
            get_settings().set("gitlab.ignore_user_ids", [1])

            async def allow_author_from_current_host():
                get_settings().set("gitlab.ignore_user_ids", [])
                return True

            monkeypatch.setattr(gp, "preload_host_settings_for_new_automatic_event", allow_author_from_current_host)
            project = FakeProject([])
            gl = FakeGitlab({PROJECT: project})
            await _run_cycle(gl, tmp_path)
            project.mergerequests = FakeMRManager([FakeMR(8)])

            agent = await _run_cycle(gl, tmp_path)

            assert _dispatched_bodies(agent) == PR_COMMAND_BODIES
        finally:
            restore_settings(snapshot)

    async def test_ignored_repo_runs_no_commands(self, tmp_path):
        snapshot = snapshot_settings(["CONFIG.IGNORE_REPOSITORIES"])
        try:
            get_settings().set("CONFIG.IGNORE_REPOSITORIES", ["^group/.*"])
            gl = FakeGitlab({PROJECT: FakeProject([])})
            await _run_cycle(gl, tmp_path)

            gl.projects = SimpleNamespace(get=lambda path: FakeProject([FakeMR(8, sha="shaX")]))
            agent = await _run_cycle(gl, tmp_path)
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_untouched_mr_notes_not_fetched(self, tmp_path):
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        discussion_scans = []
        mr.discussions = SimpleNamespace(list=lambda **kwargs: discussion_scans.append(kwargs))
        await _run_cycle(gl, tmp_path)  # same updated_at -> comment pass skips the MR

        assert discussion_scans == []

    async def test_replaced_comment_is_scanned_with_the_same_notes_count(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        old_note = FakeNote(1, "please review", PAST)
        mr = FakeMR(7, notes=[old_note], user_notes_count=1)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        new_note = FakeNote(2, "/review", PAST)
        # Deleting and replacing a note leaves the count, timestamp and throttled MR timestamp unchanged.
        mr.notes._notes[:] = [new_note]
        mr.discussions._notes[:] = [new_note]
        assert mr.updated_at == PAST
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in new_note.awardemojis.names()

    async def test_new_comment_scanned_when_updated_at_is_throttled(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 9, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7, user_notes_count=0)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(1, "/review", _future_iso())
        mr.notes._notes.append(note)
        mr.discussions._notes.append(note)
        mr.user_notes_count = 1
        # GitLab can suppress the MR touch within its one-minute throttle window.
        assert mr.updated_at == PAST
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_notes_fetch_failure_is_retried_without_an_mr_update(self, tmp_path):
        note = FakeNote(1, "/review", PAST)
        mr = FakeMR(7, notes=[note], user_notes_count=0)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # freeze

        note.created_at = _future_iso()
        mr.updated_at = _future_iso()
        mr.user_notes_count = 1
        working_notes = mr.discussions

        class FailOnceNotes:
            def __init__(self):
                self.calls = 0

            def list(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary GitLab failure")
                return working_notes.list(**kwargs)

        mr.discussions = FailOnceNotes()
        agent = await _run_cycle(gl, tmp_path)
        assert agent.handle_request.await_count == 0

        agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert mr.discussions.calls == 3

    async def test_pending_comment_retry_survives_restart(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False]))
        note.awardemojis.create({"name": "eyes"})
        mr.updated_at = _future_iso(10)

        agent = await _run_cycle(gl, tmp_path, retry_budget={})  # a fresh process/leader has no memory

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_manual_requeue_survives_restart(self, tmp_path):
        note, mr, gl, retry_budget = await _retryable_comment_cycle(tmp_path)
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False]), max_retries=0
        )
        assert retry_budget == {f"{PROJECT}:7:1": 0}
        note.awardemojis.create({"name": "eyes"})
        note.awardemojis.awards.clear()  # deleting eyes does not bump MR.updated_at

        agent = await _run_cycle(gl, tmp_path, retry_budget={})

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        assert "white_check_mark" in note.awardemojis.names()

    async def test_award_failure_does_not_cancel_another_mrs_pending_retry(self, tmp_path):
        first_note = FakeNote(1, "/review", PAST)
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note], user_notes_count=0)
        second_mr = FakeMR(8, notes=[second_note], user_notes_count=0)
        gl = await _initial_cycle(tmp_path, first_mr, second_mr)

        first_note.created_at = _future_iso(5)
        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        first_mr.user_notes_count = second_mr.user_notes_count = 1
        retry_budget = {}
        working_awards = second_note.awardemojis
        second_note.awardemojis = SimpleNamespace(list=lambda **kwargs: 1 / 0)
        await _run_cycle(
            gl, tmp_path, retry_budget=retry_budget, agent=_make_agent(side_effect=[False])
        )
        first_note.awardemojis.create({"name": "eyes"})
        assert retry_budget == {f"{PROJECT}:7:1": 2}

        second_note.awardemojis = working_awards
        agent = await _run_cycle(gl, tmp_path, retry_budget=retry_budget, agent=_make_agent())

        assert "/review --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_note_fetch_failure_recovers_older_commands_after_another_mr_advances_cursor(self, tmp_path):
        first_note = FakeNote(1, "/review", PAST)
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note])
        second_mr = FakeMR(8, notes=[second_note])
        gl = await _initial_cycle(tmp_path, first_mr, second_mr)

        first_note.created_at = _future_iso(5)
        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        first_mr.discussions = FakeFlakyManager(first_mr.discussions)
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        second_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(second_agent) == ["/review --comment_id=disc-1"]
        assert first_mr.discussions.calls == 3

    async def test_repeated_note_fetch_failures_keep_oldest_recovery_cursor(self, tmp_path, monkeypatch):
        first_note = FakeNote(1, "/review", _future_iso(5))
        second_note = FakeNote(2, "/describe", PAST)
        first_mr = FakeMR(7, notes=[first_note])
        second_mr = FakeMR(8, notes=[second_note])
        project = FakeProject([second_mr])
        gl = await _initial_cycle(tmp_path, project=project)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())
        project.mergerequests = FakeMRManager([first_mr, second_mr])

        second_note.created_at = _future_iso(10)
        first_mr.updated_at = first_note.created_at
        second_mr.updated_at = second_note.created_at
        first_mr.discussions = FakeFlakyManager(
            first_mr.discussions, failures=2, message="GitLab is still unavailable"
        )
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]
        second_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(second_agent) == []

        recovered_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1"]

    @pytest.mark.parametrize("failure_stage", ["discussions", "emojis"])
    async def test_new_mr_note_fetch_failure_recovers_after_another_mr_advances_cursor(
            self, tmp_path, monkeypatch, failure_stage):
        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        second_note = FakeNote(2, "not a command", PAST)
        second_mr = FakeMR(8, notes=[])
        project = FakeProject([second_mr])
        gl = await _initial_cycle(tmp_path, project=project)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())

        second_note.created_at = _future_iso(10)
        second_mr.notes._notes.append(second_note)
        second_mr.discussions._notes.append(second_note)
        scanned_mrs = [second_mr, first_mr] if failure_stage == "emojis" else [first_mr, second_mr]
        project.mergerequests = FakeMRManager(scanned_mrs)
        if failure_stage == "discussions":
            first_mr.discussions = FakeFlakyManager(first_mr.discussions)
        else:
            first_note.awardemojis = FakeFlakyManager(first_note.awardemojis)
        if failure_stage == "emojis":
            await _run_cycle(gl, tmp_path)
        else:
            await _run_cycle(gl, tmp_path)

        agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]
        if failure_stage == "discussions":
            assert first_mr.discussions.calls == 3
        else:
            assert first_note.awardemojis.calls == 2

    async def test_note_scan_abort_preserves_comments_on_later_new_mrs(self, tmp_path, monkeypatch):
        second_note = FakeNote(2, "not a command", PAST)
        second_mr = FakeMR(8, notes=[second_note])
        project = FakeProject([second_mr])
        gl = await _initial_cycle(tmp_path, project=project)
        monkeypatch.setattr(gp, "_dispatch_mr_event", AsyncMock())

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        later_note = FakeNote(3, "/describe", _future_iso(6))
        later_mr = FakeMR(9, notes=[later_note])
        second_note.created_at = _future_iso(10)
        project.mergerequests = FakeMRManager([second_mr, first_mr, later_mr])
        working_awards = first_note.awardemojis
        first_note.awardemojis = FakeFlakyManager(
            working_awards, message="temporary award API failure"
        )
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        first_note.awardemojis = working_awards
        agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]

    async def test_failed_new_mr_event_keeps_note_recovery_cursor(self, tmp_path, monkeypatch):
        second_note = FakeNote(2, "/describe", PAST)
        second_mr = FakeMR(8)
        project = FakeProject([second_mr])
        gl = await _initial_cycle(tmp_path, project=project)
        dispatch = AsyncMock(side_effect=[RuntimeError("repository settings unavailable"), None])
        monkeypatch.setattr(gp, "_dispatch_mr_event", dispatch)

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_mr = FakeMR(7, notes=[first_note])
        second_note.created_at = _future_iso(10)
        second_mr.notes._notes.append(second_note)
        second_mr.discussions._notes.append(second_note)
        second_mr.updated_at = second_note.created_at
        project.mergerequests = FakeMRManager([second_mr, first_mr])
        first_mr.discussions = FakeFlakyManager(first_mr.discussions)
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        recovered_agent = await _run_cycle(gl, tmp_path, agent=_make_agent())

        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1"]
        assert dispatch.await_count == 2

    async def test_new_command_scanned_when_gitlab_throttles_mr_touch(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7, updated_at=current.isoformat())
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(1, "/review", (current + timedelta(seconds=1)).isoformat())
        mr.notes = FakeNotesManager([note])
        # GitLab's note callback leaves updated_at unchanged inside its one-minute touch window.
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]

    async def test_throttled_comment_scanned_after_touch_window(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7, updated_at=current.isoformat())
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        # A scan inside GitLab's touch-throttle window cannot prove that no
        # later comment was throttled. The first scan after it must still run.
        current += timedelta(seconds=30)
        await _run_cycle(gl, tmp_path)
        note = FakeNote(1, "/review", (current + timedelta(seconds=15)).isoformat())
        mr.notes = FakeNotesManager([note])
        current += timedelta(seconds=31)

        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]

    async def test_restart_during_comment_scan_does_not_consume_update(self, tmp_path):
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        def cancel_scan(**kwargs):
            raise asyncio.CancelledError

        mr.discussions = SimpleNamespace(list=cancel_scan)
        mr.updated_at = _future_iso()
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path)

        mr.notes = FakeNotesManager([FakeNote(1, "/review", _future_iso())])
        mr.discussions = SimpleNamespace(list=mr._list_discussions)
        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]

    async def test_new_mr_cursor_survives_restart_before_comment_scan(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        gl = FakeGitlab({PROJECT: FakeProject([])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(1, "/review", (current + timedelta(seconds=5)).isoformat())
        mr = FakeMR(7, notes=[note], updated_at=note.created_at)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})

        def cancel_scan(**kwargs):
            raise asyncio.CancelledError

        mr.discussions = SimpleNamespace(list=cancel_scan)
        current += timedelta(seconds=10)
        with pytest.raises(asyncio.CancelledError):
            await _run_cycle(gl, tmp_path)

        mr.discussions = SimpleNamespace(list=mr._list_discussions)
        current += timedelta(seconds=10)
        agent = await _run_cycle(gl, tmp_path)

        assert "/review --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_emoji_fetch_failure_neither_dispatches_nor_consumes_note(self, tmp_path):
        note = FakeNote(1, "/review", _future_iso(), emojis=["eyes", "white_check_mark"])
        mr = FakeMR(7, updated_at=_future_iso(), notes=[note])
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        original_list = note.awardemojis.list
        attempts = 0

        def flaky_list(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary emoji failure")
            return original_list(**kwargs)

        note.awardemojis.list = flaky_list
        agent = await _run_cycle(gl, tmp_path)
        await _run_cycle(gl, tmp_path, agent=agent)

        assert attempts == 2
        assert agent.handle_request.await_count == 0

    async def test_failed_notes_fetch_is_retried_without_cursor_data_loss(self, tmp_path):
        first = FakeMR(7)
        second = FakeMR(8)
        gl = FakeGitlab({PROJECT: FakeProject([first, second])})
        await _run_cycle(gl, tmp_path)

        first_note = FakeNote(1, "/review", _future_iso(5))
        first_notes = FakeNotesManager([first_note])
        second.notes = FakeNotesManager([FakeNote(2, "/describe", _future_iso(10))])
        attempts = 0

        def flaky_list(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary notes failure")
            return first._list_discussions(**kwargs)

        first.notes = first_notes
        first.discussions = SimpleNamespace(list=flaky_list)
        first.updated_at = _future_iso(5)
        second.updated_at = _future_iso(10)
        agent = await _run_cycle(gl, tmp_path)
        await _run_cycle(gl, tmp_path, agent=agent)

        assert attempts == 3  # failed read, then the matching reads that validate the recovered snapshot
        assert _dispatched_bodies(agent) == ["/describe", "/review --comment_id=disc-1"]

    async def test_comment_arriving_during_multi_mr_scan_is_not_consumed_by_other_cursor(self, tmp_path):
        first = FakeMR(7)
        second = FakeMR(8)
        gl = FakeGitlab({PROJECT: FakeProject([first, second])})
        await _run_cycle(gl, tmp_path)  # freeze

        late = FakeNote(1, "/review", _future_iso(5))
        newer = FakeNote(2, "/describe", _future_iso(10))
        second.notes = FakeNotesManager([newer])
        second.updated_at = newer.created_at
        original_second_discussions = second._list_discussions

        def add_first_note_after_its_scan(**kwargs):
            first.notes = FakeNotesManager([late])
            first.updated_at = late.created_at
            return original_second_discussions(**kwargs)

        second.discussions = SimpleNamespace(list=add_first_note_after_its_scan)
        first_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(first_agent) == ["/describe"]

        # The late note predates the other MR's project-wide cursor, but was not in
        # its own MR's completed scan and must still be delivered on this retry.
        second_agent = await _run_cycle(gl, tmp_path)
        assert _dispatched_bodies(second_agent) == ["/review --comment_id=disc-1"]

    async def test_new_mr_comment_is_not_consumed_by_another_mrs_newer_note(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        existing = FakeMR(7)
        project = FakeProject([existing])
        gl = FakeGitlab({PROJECT: project})
        await _run_cycle(gl, tmp_path)

        newer = FakeNote(1, "/describe", (current + timedelta(seconds=10)).isoformat())
        existing.notes = FakeNotesManager([newer])
        existing.updated_at = newer.created_at
        original_discussions = existing._list_discussions

        def reveal_new_mr(**kwargs):
            command = FakeNote(2, "/ask why?", (current + timedelta(seconds=5)).isoformat())
            project.mergerequests._mrs.setdefault(8, FakeMR(8, notes=[command]))
            return original_discussions(**kwargs)

        existing.discussions = SimpleNamespace(list=reveal_new_mr)
        await _run_cycle(gl, tmp_path)

        agent = await _run_cycle(gl, tmp_path)

        assert "/ask why? --comment_id=disc-1" in _dispatched_bodies(agent)

    async def test_commands_beyond_first_notes_page_are_dispatched(self, tmp_path):
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        mr.notes = FakeNotesManager([
            FakeNote(i, "/describe", _future_iso(i)) for i in range(gp._NOTES_PAGE_SIZE + 1)
        ])
        mr.updated_at = _future_iso(gp._NOTES_PAGE_SIZE + 1)
        agent = await _run_cycle(gl, tmp_path)

        assert agent.handle_request.await_count == gp._NOTES_PAGE_SIZE + 1

    async def test_pagination_duplicate_does_not_consume_omitted_older_command(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        older = FakeNote(1, "/review", (current + timedelta(seconds=1)).isoformat())
        newer = FakeNote(2, "/describe", (current + timedelta(seconds=2)).isoformat())
        mr.notes = FakeNotesManager([older, newer])
        mr.updated_at = newer.created_at

        class DriftingDiscussions:
            complete = False

            def list(self, **kwargs):
                notes = [older, newer] if self.complete else [newer, newer]
                self.complete = True
                return [SimpleNamespace(id=note.discussion_id, attributes={"notes": [attrs]})
                        for note in notes
                        for attrs in [{
                            "id": note.id, "body": note.body, "created_at": note.created_at,
                            "author": note.author,
                        }]]

        mr.discussions = DriftingDiscussions()
        current += timedelta(milliseconds=500)
        drifting_agent = await _run_cycle(gl, tmp_path)
        current += timedelta(seconds=3)
        recovered_agent = await _run_cycle(gl, tmp_path)

        assert drifting_agent.handle_request.await_count == 0
        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1", "/describe"]

    async def test_changed_notes_snapshot_does_not_consume_omitted_older_command(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, tzinfo=UTC)
        monkeypatch.setattr(gp, "_now_utc", lambda: current)
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        older = FakeNote(1, "/review", (current + timedelta(seconds=1)).isoformat())
        newer = FakeNote(2, "/describe", (current + timedelta(seconds=2)).isoformat())
        mr.notes = FakeNotesManager([older, newer])
        mr.updated_at = newer.created_at

        class DriftingDiscussions:
            complete = False

            def list(self, **kwargs):
                # A deletion ahead of the next offset can omit a different note without any duplicate.
                notes = [older, newer] if self.complete else [newer]
                self.complete = True
                return [SimpleNamespace(id=note.discussion_id, attributes={"notes": [attrs]})
                        for note in notes
                        for attrs in [{
                            "id": note.id, "body": note.body, "created_at": note.created_at,
                            "author": note.author,
                        }]]

        mr.discussions = DriftingDiscussions()
        current += timedelta(seconds=3)
        drifting_agent = await _run_cycle(gl, tmp_path)
        current += timedelta(seconds=3)
        recovered_agent = await _run_cycle(gl, tmp_path)

        assert drifting_agent.handle_request.await_count == 0
        assert _dispatched_bodies(recovered_agent) == ["/review --comment_id=disc-1", "/describe"]

    def test_discussions_fetch_all_pages(self):
        calls = []
        mr = FakeMR(7)
        mr.discussions = SimpleNamespace(list=lambda **kwargs: calls.append(kwargs) or [])

        gp._get_mr_notes(mr)

        assert calls == [{"per_page": gp._NOTES_PAGE_SIZE, "get_all": True}]

    async def test_server_clock_prevents_skewed_cursor_from_dropping_comment(self, tmp_path):
        server_now = datetime.now(UTC) - timedelta(minutes=5)
        mr = FakeMR(7, updated_at=server_now.isoformat())
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)  # Legacy poller persisted its local time.

        # The comment is inside GitLab's touch throttle, so the MR timestamp stays unchanged.
        note = FakeNote(1, "/review", (server_now + timedelta(seconds=1)).isoformat())
        mr.notes._notes = [note]
        agent = await _run_cycle(gl, tmp_path, now=lambda: server_now + timedelta(seconds=2))

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]

    async def test_cursor_survives_restart(self, tmp_path):
        """Comments created while the poller was down are delivered on the next cycle."""
        gl = FakeGitlab({PROJECT: FakeProject([FakeMR(7)])})
        await _run_cycle(gl, tmp_path)

        note = FakeNote(5, "/describe", _future_iso())
        mr = FakeMR(7, notes=[note], updated_at=_future_iso())
        gl.projects = SimpleNamespace(get=lambda path: FakeProject([mr]))
        agent = await _run_cycle(gl, tmp_path, retry_budget={})
        assert _dispatched_bodies(agent) == ["/describe"]

    async def test_cursor_does_not_skip_comment_from_same_gitlab_millisecond(self, tmp_path, monkeypatch):
        current = datetime(2026, 7, 27, 10, 0, 0, 123456, tzinfo=UTC)

        class Clock:
            @staticmethod
            def now(tz):
                return current

            @staticmethod
            def fromisoformat(value):
                return datetime.fromisoformat(value)

        monkeypatch.setattr(gp, "datetime", Clock)
        mr = FakeMR(7)
        gl = FakeGitlab({PROJECT: FakeProject([mr])})
        await _run_cycle(gl, tmp_path)

        # GitLab serializes timestamps to milliseconds. This comment arrives after the preceding
        # microsecond-precision local scan, but its server timestamp falls within that same millisecond.
        note = FakeNote(1, "/review", "2026-07-27T10:00:00.123Z")
        mr.notes = FakeNotesManager([note])
        mr.updated_at = (current + timedelta(seconds=1)).isoformat()
        current += timedelta(seconds=1)

        agent = await _run_cycle(gl, tmp_path)

        assert _dispatched_bodies(agent) == ["/review --comment_id=disc-1"]


# ---------------------------------------------------------------------------
# 6. Dispatch to PRAgent
# ---------------------------------------------------------------------------

class TestDispatch:
    async def test_auto_event_surfaces_command_setup_failure(self, monkeypatch):
        agent = _make_agent()
        monkeypatch.setattr(gp, "PRAgent", lambda: agent)

        def fail_reset():
            raise RuntimeError("cache backend unavailable")

        def install_provider(url):
            context["git_provider"] = {
                url: SimpleNamespace(reset_diff_cache_for_command=fail_reset),
            }

        monkeypatch.setattr(gp, "apply_repo_settings", install_provider)

        with pytest.raises(RuntimeError, match="Automatic command failed"):
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

        assert agent.handle_request.await_count == 0

    async def test_auto_event_requires_host_settings(self, monkeypatch):
        agent = _make_agent()
        applied = []
        monkeypatch.setattr(gp, "PRAgent", lambda: agent)
        monkeypatch.setattr(gp, "preload_host_settings_for_new_automatic_event", AsyncMock(return_value=False))
        monkeypatch.setattr(gp, "apply_repo_settings", lambda url: applied.append(url))

        with pytest.raises(RuntimeError, match="Host settings could not be loaded"):
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

        assert applied == []
        assert agent.handle_request.await_count == 0
    async def test_mr_dispatch_restores_global_settings_after_failure(self, monkeypatch):
        def fail_repo_settings(_url):
            raise RuntimeError("repository settings unavailable")

        monkeypatch.setattr(gp, "apply_repo_settings", fail_repo_settings)
        with pytest.raises(RuntimeError, match="repository settings unavailable"):
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

        assert get_settings() is get_settings(use_context=False)

    async def test_comment_dispatched_with_eyes_notify(self):
        eyes_added = []
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: eyes_added.append(comment_id),
                                  react_to_outcome=lambda *args: None)
        agent = _make_agent()
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert success.success is True
        assert success.eyes_added is False
        call = agent.handle_request.await_args_list[0]
        assert call.args[0] == MR_URL
        # Webhook parity: a /review comment on a discussion is bound to it.
        assert call.args[1] == "/review --comment_id=disc-1"
        assert eyes_added == [11]

    @pytest.mark.parametrize("result", [True, False])
    async def test_comment_applies_outcome_reaction(self, result):
        outcomes = []
        provider = SimpleNamespace(
            add_eyes_reaction=lambda comment_id: None,
            react_to_outcome=lambda comment_id, succeeded: outcomes.append((comment_id, succeeded)),
        )
        agent = _make_agent(side_effect=[result])
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)

        assert success.success is result
        assert outcomes == [(note.id, result)]

    async def test_discussion_ask_keeps_its_comment_binding(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent()
        note = FakeNote(11, "/ask why?", PAST, note_type="DiscussionNote")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert agent.handle_request.await_args_list[0].args[1] == "/ask why? --comment_id=disc-1"

    async def test_file_question_uses_webhook_file_handler(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent()
        position = {"position_type": "file", "new_path": "a.py"}
        note = FakeNote(11, "/ask explain --unsafe-flag", PAST, note_type="DiffNote", position=position)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body[:2] == ["/ask", "--origin_comment_id=11"]
        assert decode_user_text_args(body[2:]) == "explain --unsafe-flag"

    async def test_auto_event_honors_host_ignored_user_ids(self, monkeypatch):
        agent = _make_agent()
        monkeypatch.setattr(gp, "PRAgent", lambda: agent)
        snapshot = snapshot_settings(["gitlab.ignore_user_ids"])
        try:
            async def load_host_settings():
                get_settings().set("gitlab.ignore_user_ids", [1])
                return True

            monkeypatch.setattr(gp, "preload_host_settings_for_new_automatic_event", load_host_settings)
            monkeypatch.setattr(gp, "apply_repo_settings", lambda url: None)
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_auto_event_applies_host_exclusions_before_repo_settings(self, monkeypatch):
        agent = _make_agent()
        monkeypatch.setattr(gp, "PRAgent", lambda: agent)
        snapshot = snapshot_settings(["CONFIG.IGNORE_REPOSITORIES"])
        try:
            get_settings().set("CONFIG.IGNORE_REPOSITORIES", ["^group/.*$"])

            def apply_untrusted_repo_settings(url):
                get_settings().set("CONFIG.IGNORE_REPOSITORIES", [])

            monkeypatch.setattr(gp, "apply_repo_settings", apply_untrusted_repo_settings)
            await gp._dispatch_mr_event("open", FakeMR(7), PROJECT, "sha1")

            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_comment_honors_host_ignored_user_ids(self, monkeypatch):
        agent = _make_agent()
        snapshot = snapshot_settings(["gitlab.ignore_user_ids"])
        try:
            monkeypatch.setattr(gp, "PRAgent", lambda: agent)
            monkeypatch.setattr(gp, "apply_host_settings",
                                lambda: get_settings().set("gitlab.ignore_user_ids", [1]))
            provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
            monkeypatch.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), FakeNote(1, "/review", PAST), PROJECT)

            assert success.success is None
            assert agent.handle_request.await_count == 0
        finally:
            restore_settings(snapshot)

    async def test_comment_applies_host_settings_before_provider(self):
        events = []
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent()
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "apply_host_settings", lambda: events.append("host"))
            mp.setattr(gp, "get_git_provider_with_context",
                       lambda pr_url: events.append("provider") or provider)
            mp.setattr(gp, "PRAgent", lambda: agent)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)

        assert events == ["host", "provider"]

    async def test_command_actor_set_from_note_author(self):
        actors = []
        request_providers = []
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None,
                                   set_command_actor=lambda actor: actors.append(actor),
                                   react_to_outcome=lambda *args: None)

        async def handle_request(pr_url, body, notify=None):
            request_providers.append(context.get("git_provider", {}).get(pr_url))
            notify()
            return True

        agent = SimpleNamespace(handle_request=handle_request)
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert actors == [1]
        assert request_providers == [provider]

    async def test_diffnote_ask_rewritten_to_ask_line(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent()
        position = {
            "new_path": "a.py",
            "line_range": {"start": {"new_line": 1}, "end": {"new_line": 2}},
        }
        note = FakeNote(11, "/ask why?", PAST, note_type="DiffNote", position=position)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == [
            "/ask_line",
            "--line_start=1",
            "--line_end=2",
            "--side=RIGHT",
            "--file_name=a.py",
            "--comment_id=disc-1",
            "--origin_comment_id=11",
            "why?",
        ]

    async def test_known_command_setup_failure_is_retryable(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent(side_effect=[False], acknowledge=False)
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)

        assert success.success is False
    @pytest.mark.parametrize("command", ["/ask", "/ask_question"])
    async def test_threaded_ask_keeps_reply_in_discussion(self, command):
        agent = _make_agent()
        note = FakeNote(11, f"{command} why?", PAST, note_type="DiscussionNote")
        await _dispatch_command(agent, note)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == f"{command} why? --comment_id=disc-1"

    async def test_whole_file_ask_uses_file_question_context(self):
        agent = _make_agent()
        note = FakeNote(
            11, "/ask why this file?", PAST, note_type="DiffNote",
            position={"position_type": "file", "new_path": "a.py"},
        )
        await _dispatch_command(agent, note)
        body = agent.handle_request.await_args_list[0].args[1]
        assert body == ["/ask", "--origin_comment_id=11", encode_user_text_arg("why this file?")]

    async def test_unknown_command_is_not_a_failed_dispatch(self):
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=False))  # notify is never called
        note = FakeNote(11, "/not_a_command", PAST)
        result = await _dispatch_command(agent, note)
        assert result.success is None

    async def test_known_command_failure_before_notify_is_retriable(self):
        agent = SimpleNamespace(handle_request=AsyncMock(return_value=False))  # setup fails before notify
        note = FakeNote(11, "/review", PAST)
        result = await _dispatch_command(agent, note)
        assert result.success is False

    async def test_failed_command_returns_false(self):
        provider = SimpleNamespace(add_eyes_reaction=lambda comment_id: None, react_to_outcome=lambda *args: None)
        agent = _make_agent(side_effect=[False])
        note = FakeNote(11, "/review", PAST)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(gp, "PRAgent", lambda: agent)
            mp.setattr(gp, "get_git_provider_with_context", lambda pr_url: provider)
            success = await gp._dispatch_command_comment(FakeMR(7), note, PROJECT)
        assert success.success is False

    async def test_dispatch_error_restores_request_context(self, monkeypatch):
        def fail_host_settings():
            raise RuntimeError("host settings unavailable")

        monkeypatch.setattr(gp, "apply_host_settings", fail_host_settings)

        with pytest.raises(RuntimeError, match="host settings unavailable"):
            await gp._dispatch_command_comment(FakeMR(7), FakeNote(11, "/review", PAST), PROJECT)

        assert not context.exists()


class TestPollingLoop:
    async def _run_client_setup(self, monkeypatch, auth_method="oauth_token", ssl_verify=True, overrides=None,
                                host_overrides=None):
        values = {
            "gitlab.polling_projects": [PROJECT],
            "GITLAB.URL": "https://gitlab.example.com",
            "GITLAB.PERSONAL_ACCESS_TOKEN": "token",
            "gitlab.polling_interval": 30,
            "gitlab.polling_data_dir": "/tmp/unused",
            "gitlab.polling_max_comment_retries": 2,
            "GITLAB.AUTH_TYPE": auth_method,
            "GITLAB.SSL_VERIFY": ssl_verify,
        }
        values.update(overrides or {})
        settings = SimpleNamespace(
            config=SimpleNamespace(),
            get=lambda key, default=None: values.get(key, default),
        )
        client = SimpleNamespace(
            auth=lambda: None,
            user=SimpleNamespace(id=BOT_ID),
            session=SimpleNamespace(hooks={"response": []}),
        )
        client_kwargs = {}
        refreshed = []

        def build_client(**kwargs):
            client_kwargs.update(kwargs)
            return client

        monkeypatch.setattr(gp, "get_settings", lambda: settings)
        if host_overrides:
            monkeypatch.setattr(gp, "apply_host_settings", lambda: values.update(host_overrides))
        monkeypatch.setattr(gp.gitlab, "Gitlab", build_client)
        monkeypatch.setattr(gp, "get_http_request_timeout", lambda: 12.5)
        monkeypatch.setattr(gp, "refresh_session_request_timeout", refreshed.append)
        monkeypatch.setattr(
            gp.asyncio, "Event", lambda: SimpleNamespace(is_set=lambda: True, set=lambda: None)
        )
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda *args: None)

        await gp.polling_loop()
        return client_kwargs, refreshed, client

    async def test_gitlab_client_uses_timeout_and_normalizes_ssl(self, monkeypatch):
        client_kwargs, refreshed, client = await self._run_client_setup(monkeypatch, ssl_verify="false")

        assert client_kwargs == {
            "url": "https://gitlab.example.com",
            "oauth_token": "token",
            "ssl_verify": False,
            "timeout": 12.5,
        }
        assert refreshed == [client]

    async def test_host_settings_are_loaded_before_startup_configuration(self, monkeypatch):
        client_kwargs, _, _ = await self._run_client_setup(
            monkeypatch,
            overrides={"gitlab.polling_projects": []},
            host_overrides={
                "gitlab.polling_projects": [PROJECT],
                "GITLAB.URL": "https://host-settings.example.com",
            },
        )

        assert client_kwargs["url"] == "https://host-settings.example.com"

    async def test_gitlab_client_rejects_unknown_auth_type(self, monkeypatch):
        with pytest.raises(ValueError, match="Unsupported GITLAB.AUTH_TYPE"):
            await self._run_client_setup(monkeypatch, auth_method="unknown")

    @pytest.mark.parametrize("value", [0, -1])
    async def test_rejects_non_positive_poll_interval(self, monkeypatch, value):
        with pytest.raises(ValueError, match="gitlab.polling_interval"):
            await self._run_client_setup(monkeypatch, overrides={"gitlab.polling_interval": value})

    async def test_rejects_negative_comment_retry_limit(self, monkeypatch):
        with pytest.raises(ValueError, match="gitlab.polling_max_comment_retries"):
            await self._run_client_setup(
                monkeypatch, overrides={"gitlab.polling_max_comment_retries": -1}
            )

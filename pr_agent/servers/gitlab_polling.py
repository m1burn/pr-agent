"""Standalone GitLab polling server - a transport alternative to webhooks.

Reuses the webhook server's logic read-only (``_perform_commands_gitlab``,
``is_bot_user``, ``handle_ask_line`` from pr_agent.servers.gitlab_webhook)
and dispatches comments to PRAgent directly, reusing webhook behavior for
supported events. Polling only *transports* events.

Run directly (see the ``gitlab_polling`` Docker target):

    python pr_agent/servers/gitlab_polling.py

Multiple instances may be started (e.g. several workers or replicas): only
one holds the file lock under ``polling_data_dir`` at a time, the rest
stand by and take over if the holder exits.

Processed-comment deduplication is stored in GitLab itself: a comment that
PR-Agent picked up carries the bot's ``eyes`` reaction (added via the
notify callback), and a successfully processed one additionally carries
``white_check_mark``. A failed comment carries an ``eyes`` requeue marker (possibly
alongside a configured outcome reaction) and is retried a bounded number of times;
deleting the bot's ``eyes`` reaction on the failed comment re-queues it. Because
this marker lives on the comment, the poller skips comments already handled by a
webhook. Pickup is not atomic across transports, so the webhook server and poller
must not handle the same project concurrently.
"""

import asyncio
import copy
import errno
import fcntl
import hashlib
import json
import os
import signal
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import gitlab
import uvicorn
from gitlab.exceptions import GitlabGetError
from starlette_context import context

from pr_agent.agent.command_registry import command_takes_comment_id, resolve_command
from pr_agent.agent.pr_agent import PRAgent, prepare_command
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.run_details import command_failed, init_run_details
from pr_agent.algo.setting_utils import _as_bool_setting, _as_ssl_verify_setting, normalize_setting_list
from pr_agent.config_loader import get_settings, global_settings, safe_request_cycle_context
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.git_provider import DEFAULT_START_REACTION, get_reaction_setting
from pr_agent.git_providers.request_timeout import get_http_request_timeout, refresh_session_request_timeout
from pr_agent.git_providers.utils import apply_host_settings, apply_repo_settings
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.servers.gitlab_webhook import (
    _perform_commands_gitlab,
    handle_ask_line,
    handle_file_question,
    is_bot_user,
    is_draft,
    revoke_auto_approval_on_push,
    should_process_pr_logic,
)
from pr_agent.servers.utils import (
    auto_feedback_disabled,
    dedupe_review_commands,
    get_include_pr_labels,
    get_pr_commands,
    is_ask_command_comment,
    preload_host_settings_for_new_automatic_event,
    shared_should_process_pr_logic,
)

setup_logger(fmt=LoggingFormat.JSON, level=get_settings().get("CONFIG.LOG_LEVEL", "DEBUG"))

_EYES_EMOJI = "eyes"  # added by PR-Agent itself when a command starts (notify callback)
_DONE_EMOJI = "white_check_mark"  # added by the poller after successful processing
_NOTES_PAGE_SIZE = 100
_RETRY_WITHOUT_EYES = -1  # Exhausted and never acknowledged; distinct from an exhausted, marked failure.
_GITLAB_NOTE_TOUCH_THROTTLE = timedelta(minutes=1)

# The state dir may live on a network mount (the App Service /home share), where a
# rename(2) issued right after a create can transiently fail on the SMB client before
# giving up with a fresh unique tmp name.
_SAVE_RETRY_ERRNOS = frozenset({errno.ENOENT, errno.EACCES, errno.EBUSY, errno.EXDEV})
_SAVE_RETRY_ATTEMPTS = 3
_SAVE_RETRY_BACKOFF_SECS = 0.5


def _now_utc() -> datetime:
    # GitLab API timestamps have millisecond precision. Truncate the local cursor too, so a note
    # created later in the same server millisecond cannot sort before a scan that never saw it.
    now = datetime.now(UTC)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _parse_ts(value) -> datetime | None:
    """Parse a GitLab API timestamp into an aware datetime; None when missing/unparseable."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (ValueError, TypeError):
        return None


class _GitLabClock:
    """Estimate GitLab's clock from HTTP Date headers, without assuming synchronized hosts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._observation = None

    def observe(self, response, *args, **kwargs):
        # Requests response hooks must contain their own errors. Keep the last valid server time;
        # returning None leaves the response unchanged.
        received_at = time.monotonic()
        try:
            value = parsedate_to_datetime(response.headers["Date"])
            if not value.tzinfo:
                value = value.replace(tzinfo=UTC)
            value = value.astimezone(UTC)
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        with self._lock:
            self._observation = (value, received_at)

    def now(self) -> datetime | None:
        with self._lock:
            observation = self._observation
        if observation is None:
            return None
        origin, received_at = observation
        value = origin + timedelta(seconds=time.monotonic() - received_at)
        # Match GitLab note timestamps' millisecond precision. The Date header itself has only
        # second precision, so this estimate is conservative by less than one second at receipt.
        return value.replace(microsecond=value.microsecond // 1000 * 1000)


def _not_after_now(value: datetime | None, current: datetime) -> datetime:
    if value is None:
        return current
    if value <= current:
        return value
    # A future cursor came from a different clock. Its offset is unknowable, so replay rather
    # than dropping notes; reactions and persisted outcomes deduplicate anything already handled.
    return datetime.min.replace(tzinfo=UTC)


def _project_slug(project_path: str) -> str:
    # Keep slashes distinct from literal underscores so different projects cannot share state.
    return quote(project_path, safe="")


def _state_path(data_dir: str, project_path: str) -> str:
    slug = _project_slug(project_path)
    if len(slug) > 180:
        # Leave room for the state suffix and the temporary-file suffix under common NAME_MAX limits.
        digest = hashlib.sha256(project_path.encode("utf-8")).hexdigest()
        slug = f"{slug[:180 - len(digest) - 1]}-{digest}"
    return os.path.join(data_dir, f"{slug}.state.json")


def _polling_projects() -> list[str]:
    """Projects to poll, from gitlab.polling_projects."""
    projects = get_settings().get("gitlab.polling_projects", []) or []
    if isinstance(projects, str):
        projects = [projects]
    unique = {}
    for project in projects:
        if isinstance(project, str) and project.strip():
            project = project.strip()
            # GitLab resolves project full paths case-insensitively; variants must not
            # poll the same project with independent event state.
            unique.setdefault(project.casefold(), project)
    return list(unique.values())


def _load_json_state(path: str) -> dict:
    """Load a JSON state file; empty dict when missing/corrupt/not an object."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_json_state(path: str, state: dict) -> None:
    """Persist a JSON state file atomically (tmp file + os.replace).

    On network mounts (e.g. the App Service /home SMB share) a rename issued
    right after a create can transiently fail because the just-closed tmp
    handle is still in the client's deferred-close window; the client reports
    it as ENOENT even though the file exists. Retry a few times with a fresh
    unique tmp name (reusing the same tmp path can itself hit a stale
    delete-pending state on SMB) before giving up and re-raising.
    """
    parent_dir = os.path.dirname(path)
    for attempt in range(1, _SAVE_RETRY_ATTEMPTS + 1):
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
            return
        except OSError as e:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if e.errno not in _SAVE_RETRY_ERRNOS or attempt == _SAVE_RETRY_ATTEMPTS:
                raise
            time.sleep(_SAVE_RETRY_BACKOFF_SECS * attempt)


def _try_acquire_lock(lock_path: str):
    """Take an exclusive non-blocking flock; return the open file holding it, or None.

    The caller must keep the returned file object open for the lock to remain
    held; closing it (or process exit) releases the lock.
    """
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    fd = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    except OSError:
        fd.close()
        raise
    fd.seek(0)
    fd.truncate()
    fd.write(str(os.getpid()))
    fd.flush()
    return fd


# ---------------------------------------------------------------------------
# Webhook-payload probes (feed the webhook server's own helpers)
# ---------------------------------------------------------------------------

def _is_bot(obj) -> bool:
    """Bot detection via the webhook server's is_bot_user on the complete author."""
    author = getattr(obj, "author", None)
    return is_bot_user({"user": author if isinstance(author, dict) else {}})


def _is_non_user_note(note) -> bool:
    """Ignore internal and system notes; the webhook route only processes user comment events."""
    return bool(getattr(note, "confidential", False) or getattr(note, "internal", False)
                or getattr(note, "system", False))


def _resolve_draft(mr) -> bool:
    draft = getattr(mr, "draft", None)
    if draft is not None:
        return bool(draft)
    work_in_progress = getattr(mr, "work_in_progress", None)
    if work_in_progress is not None:
        return bool(work_in_progress)
    # GitLab before 16 may expose draft status only through the title webhook fallback.
    return "Draft:" in (getattr(mr, "title", "") or "")


def _build_mr_payload(mr, project_path: str, sha: str | None) -> dict:
    """Webhook-shaped merge_request payload for the shared webhook helpers.

    Contains the fields consumed by should_process_pr_logic (called inside
    _perform_commands_gitlab) and is_bot_user.
    """
    author = getattr(mr, "author", None)
    if not isinstance(author, dict):
        author = {}
    return {
        "object_kind": "merge_request",
        "user": {
            "username": author.get("username", "") or "",
            "name": author.get("name", "") or "",
        },
        "project": {"path_with_namespace": project_path},
        "object_attributes": {
            "iid": mr.iid,
            "title": getattr(mr, "title", "") or "",
            "source_branch": getattr(mr, "source_branch", "") or "",
            "target_branch": getattr(mr, "target_branch", "") or "",
            "draft": _resolve_draft(mr),
            "labels": [{"title": label} for label in (getattr(mr, "labels", None) or [])
                       if isinstance(label, str)],
            "url": getattr(mr, "web_url", "") or "",
            "last_commit": {"id": sha} if sha else {},
        },
    }


def _ask_diff_body(body: str, note, mr_url: str) -> list[str] | str:
    """Rewrite a DiffNote /ask through the webhook's whole-file and line handlers."""
    probe = {"object_attributes": {
        "id": getattr(note, "id", None),
        "url": getattr(note, "url", None),
        "position": getattr(note, "position", None),
        "discussion_id": getattr(note, "discussion_id", None),
    }}
    return handle_file_question(body, probe, mr_url) or handle_ask_line(body, probe)


# ---------------------------------------------------------------------------
# Pure decision helpers (unit-tested without any GitLab objects)
# ---------------------------------------------------------------------------

def _decide_mr_event(prev: dict | None, entry: dict, *, bot: bool = False,
                     initialized: bool) -> str | None:
    """Map an MR's state transition to an event kind.

    New MRs open only when initialized and a SHA is available. A missing SHA leaves
    the opening pending. Draft-to-ready and head-SHA transitions map to their event
    kinds; bot-authored MRs never fire when ``bot`` is supplied by the caller.
    """
    if bot:
        return None
    if prev is None:
        if not initialized or not entry["sha"]:
            return None
        return "open"
    if prev.get("pending_open"):
        return "open" if entry["sha"] else None
    if prev.get("draft") and not entry["draft"]:
        return "draft_ready"
    prev_sha = prev.get("sha")
    if entry["sha"] and prev_sha and entry["sha"] != prev_sha:
        return "push"
    return None


def _should_deliver_note(body: str, created_at: datetime | None, own_emojis: set,
                         cursor: datetime, retries_left: int | None, tracked: bool = False) -> bool:
    """Decide whether a comment is new, retryable, or manually re-queued.

    New comments meet the cursor; tracked retries can be older. ``None`` means no
    previous failure, while zero denotes an exhausted budget and -1 an exhausted,
    unacknowledged one. A white check mark is complete; eyes permits retries only
    with budget remaining.
    """
    if not body or not body.strip().startswith("/") or created_at is None:
        return False
    if _DONE_EMOJI in own_emojis:
        return False
    if retries_left == _RETRY_WITHOUT_EYES and _EYES_EMOJI not in own_emojis:
        return False
    if _EYES_EMOJI in own_emojis:
        return bool(retries_left and retries_left > 0)
    if tracked:
        return True
    if created_at < cursor and not retries_left:
        return False
    return retries_left is None or retries_left > 0


# ---------------------------------------------------------------------------
# GitLab API helpers (all blocking; called via asyncio.to_thread)
# ---------------------------------------------------------------------------

def _own_emoji_names(note, our_user_id) -> set | None:
    """Emoji names our bot user awarded on a note; None when they cannot be read."""
    names = set()
    try:
        for award in note.awardemojis.list(get_all=True):
            user = getattr(award, "user", None)
            uid = user.get("id") if isinstance(user, dict) else getattr(user, "id", None)
            if uid == our_user_id:
                names.add(getattr(award, "name", ""))
    except Exception as e:
        get_logger().warning(f"Failed to fetch award emojis for note {note.id}: {e}")
        return None
    return names


def _add_award(note, name: str) -> bool:
    try:
        note.awardemojis.create({"name": name})
        return True
    except Exception as e:
        get_logger().warning(f"Failed to add '{name}' reaction to note {note.id}: {e}")
        return False


def _get_mr_notes(mr):
    """Materialize notes from the Discussions API, or return None after pagination drift."""
    def read_snapshot():
        notes = {}
        # The Notes API omits DiscussionNote replies; lazy REST objects add working award-emoji managers
        # without another GET per note, while the discussion attributes restore context absent from that API.
        discussions = mr.discussions.list(per_page=_NOTES_PAGE_SIZE, get_all=True)
        for discussion in discussions:
            for attrs in discussion.attributes.get("notes", []):
                if attrs["id"] in notes:
                    # A repeated note means offset pagination shifted. Another note may have been
                    # omitted, so retry before advancing the cursor past it.
                    return None
                note = mr.notes.get(attrs["id"], lazy=True)
                for name, value in attrs.items():
                    setattr(note, name, value)
                note.discussion_id = discussion.id
                notes[note.id] = note
        return notes

    notes = read_snapshot()
    if notes is None:
        return None
    if not notes:
        return []
    verified_notes = read_snapshot()
    if verified_notes is None or notes.keys() != verified_notes.keys():
        # Deleting an earlier discussion can omit a different note without producing a duplicate.
        # A second complete snapshot makes that omission visible before the cursor advances.
        return None
    return list(verified_notes.values())


def _get_mr_head_sha(mr, project) -> str | None:
    """Head SHA of an MR, fetching the full MR when the list endpoint omitted it."""
    sha = getattr(mr, "sha", None)
    if sha:
        return sha
    full_mr = project.mergerequests.get(mr.iid)
    return getattr(full_mr, "sha", None) or None


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

class _OutcomeTrackingAgent:
    """Expose failures from PRAgent while the shared webhook helper contains them."""

    def __init__(self):
        self.agent = PRAgent()
        self.failed = False
        self.requests = 0

    async def handle_request(self, *args, **kwargs):
        self.requests += 1
        try:
            result = await self.agent.handle_request(*args, **kwargs)
        except Exception:
            self.failed = True
            raise
        if result is not RequestOutcome.SKIPPED and (not result or command_failed()):
            self.failed = True
        return result


async def _perform_mr_commands(commands_conf: str, url: str, log_context: dict, data: dict) -> None:
    # The shared helper contains preparation errors before the agent can observe them. Check them in
    # disposable settings first, but only when the helper's policy gates allow command preparation.
    feedback_on_draft = _as_bool_setting(get_settings().get("gitlab.feedback_on_draft_pr", False))
    commands_allowed = not (is_draft(data) and not feedback_on_draft) and not auto_feedback_disabled()
    expected_requests = 0
    if commands_allowed:
        commands_allowed = await asyncio.to_thread(should_process_pr_logic, data)
    if commands_allowed:
        commands = (
            get_pr_commands("gitlab")
            if commands_conf == "pr_commands"
            else dedupe_review_commands(normalize_setting_list(get_settings().get(f"gitlab.{commands_conf}", {})))
        )
        expected_requests = len(commands)
        with safe_request_cycle_context({"settings": copy.deepcopy(get_settings())}):
            get_settings().set("config.is_auto_command", True)
            for command in commands:
                prepare_command(command)

    agent = _OutcomeTrackingAgent()
    result = await _perform_commands_gitlab(commands_conf, agent, url, log_context, data)
    # The helper also contains setup errors (such as diff-cache resets) before the agent sees a request.
    if result is not RequestOutcome.SKIPPED and agent.requests != expected_requests:
        agent.failed = True
    if agent.failed:
        raise RuntimeError(f"Automatic command failed for {url}")


async def _dispatch_mr_event(kind: str, mr, project_path: str, sha: str | None,
                             sha_changed: bool = False) -> None:
    """Run the auto-review commands for a detected MR transition.

    Uses the webhook server's own _perform_commands_gitlab (which applies
    repo settings, honors disable_auto_feedback, and re-checks the ignore
    filters via should_process_pr_logic). Mirrors the webhook route's
    merge_request branch: open/reopen and a draft-ready MR without draft
    feedback run gitlab.pr_commands; a draft-ready MR whose drafts already
    get feedback only runs the push half of the change; a head-SHA change
    runs gitlab.push_commands only when push triggers are enabled. Each
    event is handled in a fresh settings context so repo-specific overrides
    never leak into the next event (same as the webhook's per-request
    isolation).
    """
    url = getattr(mr, "web_url", "") or ""
    data = _build_mr_payload(mr, project_path, sha)
    log_context = {"server_type": "gitlab_poller", "project": project_path,
                   "action": kind, "event": "merge_request", "api_url": url}
    with safe_request_cycle_context({"settings": copy.deepcopy(global_settings)}):
        if not await preload_host_settings_for_new_automatic_event():
            raise RuntimeError(f"Host settings could not be loaded: {url}")
        # Bot filters can change in the current external Host source.
        if _is_bot(mr):
            return
        # Mirror the webhook: evaluate host exclusions before untrusted
        # repository settings can replace them.
        prefilter_allowed = (
            shared_should_process_pr_logic(data, provider="gitlab", check_include_labels=False)
            if get_include_pr_labels() else should_process_pr_logic(data)
        )
        if not prefilter_allowed:
            return
        apply_repo_settings(url)
        if kind == "push":
            if not get_settings().get("gitlab.push_commands", {}) or not _as_bool_setting(
                    get_settings().get("gitlab.handle_push_trigger", False),
                    setting_name="gitlab.handle_push_trigger"):
                get_logger().info("Push event, but no push commands found or push trigger is disabled")
                return
            await _perform_mr_commands("push_commands", url, log_context, data)
        elif kind == "draft_ready" and _as_bool_setting(
                get_settings().get("gitlab.feedback_on_draft_pr", False),
                setting_name="gitlab.feedback_on_draft_pr"):
            # Webhook parity: when drafts already get feedback, a draft-ready update only
            # runs the push half of the change (see gitlab_webhook's is_draft_ready branch).
            if sha_changed and get_settings().get("gitlab.push_commands", {}) and _as_bool_setting(
                    get_settings().get("gitlab.handle_push_trigger", False),
                    setting_name="gitlab.handle_push_trigger"):
                get_logger().debug(f"A push event has been received: {url}")
                await _perform_mr_commands("push_commands", url, log_context, data)
        else:  # "open" and a draft-ready MR without draft feedback behave like an opened MR
            await _perform_mr_commands("pr_commands", url, log_context, data)


@dataclass(frozen=True)
class _CommandResult:
    success: bool | None
    eyes_added: bool = False


async def _dispatch_command_comment(mr, note, project_path: str) -> _CommandResult:
    """Return command success (None when skipped) and whether its 'eyes' start reaction was added."""
    url = getattr(mr, "web_url", "") or ""
    body = getattr(note, "body", "") or ""
    note_type = getattr(note, "type", None)
    discussion_id = getattr(note, "discussion_id", None)
    command = body.split(maxsplit=1)[0].lower() if isinstance(body, str) and body.strip() else ""
    if (discussion_id and command_takes_comment_id(command) and (
            not note_type or (note_type == "DiscussionNote" and command in ("/ask", "/ask_question")))):
        body = f"{body} --comment_id={discussion_id}"
    author = getattr(note, "author", None)
    sender_id = author.get("id") if isinstance(author, dict) else None
    sender = author.get("username", "unknown") if isinstance(author, dict) else "unknown"
    with safe_request_cycle_context({"settings": copy.deepcopy(global_settings)}):
        if note_type == "DiffNote" and is_ask_command_comment(body):
            body = _ask_diff_body(body, note, url)
        log_context = {"server_type": "gitlab_poller", "project": project_path,
                       "action": body, "event": "comment", "api_url": url, "sender": sender}
        await asyncio.to_thread(apply_host_settings)
        if _is_bot(note):
            return _CommandResult(None)
        provider = await asyncio.to_thread(get_git_provider_with_context, pr_url=url)
        context["git_provider"] = {url: provider}
        if isinstance(sender_id, int) and sender_id and hasattr(provider, "set_command_actor"):
            provider.set_command_actor(sender_id)
        with get_logger().contextualize(**log_context):
            init_run_details()
            dispatched = False
            eyes_added = False

            def notify_start_reaction():
                nonlocal dispatched, eyes_added
                dispatched = True
                reaction_id = provider.add_eyes_reaction(note.id)
                eyes_added = reaction_id is not None and get_reaction_setting(
                    "reaction_on_start", DEFAULT_START_REACTION
                ) == _EYES_EMOJI

            result = await PRAgent().handle_request(url, body, notify=notify_start_reaction)
            if result is RequestOutcome.SKIPPED or (not dispatched and resolve_command(command) is None):
                return _CommandResult(None, eyes_added)
            if not dispatched:
                return _CommandResult(False, eyes_added)
            succeeded = bool(result) and not command_failed()
            try:
                await asyncio.to_thread(provider.react_to_outcome, note.id, succeeded)
            except Exception as e:
                get_logger().warning(f"Failed to add outcome reaction to note {note.id}: {e}")
            return _CommandResult(succeeded, eyes_added)


async def _revoke_stale_approval(mr, project_path: str, prev: dict, sha: str | None) -> None:
    """Mirror the webhook's pre-filter approval revocation for pushes and retargets."""
    previous_sha = prev.get("sha")
    pushed = bool(previous_sha and sha and previous_sha != sha)
    previous_target = prev.get("target_branch")
    target_branch = getattr(mr, "target_branch", "") or ""
    retargeted = bool(previous_target and target_branch and previous_target != target_branch)
    if not pushed and not retargeted:
        return

    data = _build_mr_payload(mr, project_path, sha)
    data["object_attributes"].update(action="update", oldrev=previous_sha if pushed else None)
    if retargeted:
        data["changes"] = {"target_branch": {"previous": previous_target, "current": target_branch}}
    with safe_request_cycle_context({"settings": copy.deepcopy(global_settings)}):
        await asyncio.to_thread(revoke_auto_approval_on_push, data)


# ---------------------------------------------------------------------------
# Polling core
# ---------------------------------------------------------------------------

async def _poll_project(gl, project_path: str, data_dir: str, our_user_id,
                        retry_budget: dict, max_retries: int, now=None) -> None:
    """Run one poll cycle for a single project."""
    max_retries = max(0, max_retries)

    def cycle_now() -> datetime:
        if now is not None:
            return now() or _now_utc()
        return _now_utc()

    state_file = _state_path(data_dir, project_path)
    state = _load_json_state(state_file)
    initialized = bool(state.get("initialized"))
    # The project cursor is only the fallback for MRs without their own cursor. Advance it
    # from the poll start, not from notes on other MRs that may not have been listed yet.
    new_cursor = cycle_now()
    saved_cursor = _parse_ts(state.get("notes_cursor"))
    # Rewind cursors persisted by an older poller whose local clock ran ahead of GitLab.
    cycle_cursor = _not_after_now(saved_cursor, new_cursor)
    mrs_state = state.get("mrs")
    if not isinstance(mrs_state, dict):
        mrs_state = {}
    project_prefix = f"{project_path}:"
    # Disk is authoritative after another lock holder has polled this project; do not
    # resurrect retry entries completed or cleared while this process was standing by.
    for retry_id in list(retry_budget):
        if retry_id.startswith(project_prefix):
            retry_budget.pop(retry_id, None)
    saved_retry_budget = state.get("retry_budget")
    if isinstance(saved_retry_budget, dict):
        retry_budget.update({key: value for key, value in saved_retry_budget.items()
                             if isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)})
    retry_eyes = state.get("retry_eyes")
    if not isinstance(retry_eyes, dict):
        retry_eyes = {}
    retry_in_flight = state.get("retry_in_flight")
    if not isinstance(retry_in_flight, list):
        retry_in_flight = []
    retry_in_flight = {retry_id for retry_id in retry_in_flight if isinstance(retry_id, str)}
    policy_skips = state.get("policy_skips")
    if not isinstance(policy_skips, list):
        policy_skips = []
    policy_skips = {retry_id for retry_id in policy_skips if isinstance(retry_id, str)}

    project = await asyncio.to_thread(gl.projects.get, project_path)
    open_mrs = await asyncio.to_thread(project.mergerequests.list, state="opened", get_all=True)
    verified_open_mrs = await asyncio.to_thread(project.mergerequests.list, state="opened", get_all=True)
    if (len({mr.iid for mr in open_mrs}) != len(open_mrs)
            or len({mr.iid for mr in verified_open_mrs}) != len(verified_open_mrs)
            or {mr.iid for mr in open_mrs} != {mr.iid for mr in verified_open_mrs}):
        # A repeated item or changed snapshot can mean offset pagination omitted an MR. Do not
        # advance cursors past comments on an omitted new MR or later mistake an omitted existing
        # MR for a new one.
        get_logger().warning(f"Merge request listing was unstable during poll of '{project_path}'; retrying")
        return
    open_mrs = verified_open_mrs
    open_mrs = list({mr.iid: mr for mr in open_mrs}.values())
    if initialized:
        listed_iids = {str(mr.iid) for mr in open_mrs}
        for iid in mrs_state.keys() - listed_iids:
            # Insertions during offset pagination can shift an open MR out of the listing. Do not
            # mistake that omission for a close and later dispatch a spurious reopen.
            try:
                missing_mr = await asyncio.to_thread(project.mergerequests.get, int(iid))
            except GitlabGetError as e:
                if e.response_code == 404:
                    continue
                raise
            if getattr(missing_mr, "state", "opened") == "opened":
                open_mrs.append(missing_mr)
    open_retry_prefixes = tuple(f"{project_prefix}{mr.iid}:" for mr in open_mrs)
    for retry_id in list(retry_budget):
        if retry_id.startswith(project_prefix) and not retry_id.startswith(open_retry_prefixes):
            retry_budget.pop(retry_id, None)
    for retry_id in list(retry_eyes):
        if not retry_id.startswith(open_retry_prefixes):
            retry_eyes.pop(retry_id, None)
    for retry_id in list(retry_in_flight):
        if not retry_id.startswith(open_retry_prefixes):
            retry_in_flight.discard(retry_id)
    for retry_id in list(policy_skips):
        if not retry_id.startswith(open_retry_prefixes):
            policy_skips.discard(retry_id)

    new_mrs_state = {}
    defer_notes_cursor = False
    unvisited_mrs_state = {
        str(mr.iid): mrs_state[str(mr.iid)] for mr in open_mrs
        if isinstance(mrs_state.get(str(mr.iid)), dict)
    }

    def _persist(*, advance_notes_cursor: bool = True) -> None:
        _save_json_state(state_file, {
            "initialized": True,
            "notes_cursor": (new_cursor if advance_notes_cursor else cycle_cursor).isoformat(),
            "mrs": {**unvisited_mrs_state, **new_mrs_state},
            "retry_budget": {key: value for key, value in retry_budget.items()
                             if key.startswith(open_retry_prefixes)},
            "retry_eyes": retry_eyes,
            "retry_in_flight": sorted(retry_in_flight),
            "policy_skips": sorted(policy_skips),
        })

    # --- MR pass: auto-review for opened/pushed/readied MRs ---
    for mr in open_mrs:
        iid = str(mr.iid)
        prev = mrs_state.get(iid)
        if not isinstance(prev, dict):
            prev = None
        try:
            sha = await asyncio.to_thread(_get_mr_head_sha, mr, project)
        except Exception as e:
            get_logger().warning(f"Failed to resolve head SHA for MR {mr.web_url}: {e}")
            sha = None
        entry = {
            "sha": sha or (prev or {}).get("sha"),
            "draft": _resolve_draft(mr),
            "target_branch": getattr(mr, "target_branch", "") or "",
            "updated_at": getattr(mr, "updated_at", None),
            "notes_updated_at": (prev or {}).get("notes_updated_at"),
            "notes_scanned_at": (prev or {}).get("notes_scanned_at"),
            # Keep the previous high-water mark durable before a new MR's first scan.
            "notes_cursor": (prev or {}).get("notes_cursor") or cycle_cursor.isoformat(),
        }
        entry["pending_open"] = bool(
            initialized and not entry["sha"] and (prev is None or prev.get("pending_open"))
        )
        if initialized and prev is not None:
            try:
                await _revoke_stale_approval(mr, project_path, prev, entry["sha"])
            except Exception as e:
                get_logger().exception(f"Failed to revoke stale approval for MR {mr.web_url}: {e}")
        kind = _decide_mr_event(prev, entry, initialized=initialized)
        if prev is None and initialized and not entry["sha"]:
            # This MR is not scanned below. Keep its unseen commands inside the next cycle's cursor window.
            defer_notes_cursor = True
            unvisited_mrs_state.pop(iid, None)
            continue
        event_completed = False
        if kind:
            prev_sha = (prev or {}).get("sha")
            sha_changed = bool(entry["sha"] and prev_sha and entry["sha"] != prev_sha)
            get_logger().info(f"Polled MR transition '{kind}' for {mr.web_url}")
            try:
                await _dispatch_mr_event(kind, mr, project_path, entry["sha"], sha_changed=sha_changed)
                event_completed = True
            except Exception as e:
                get_logger().exception(f"Failed to dispatch {kind} event for MR {mr.web_url}: {e}")
                # Do not consume an undelivered transition. Keep a first opening pending so its
                # comments still have state below; existing MRs retry from their previous state.
                entry = dict(prev) if prev is not None else {**entry, "pending_open": True}
        unvisited_mrs_state.pop(iid, None)
        new_mrs_state[iid] = entry  # closed MRs vanish from open_mrs and are pruned here
        if event_completed:
            # Do not repeat a delivered event after interruption during a later MR's lookup or dispatch.
            _persist(advance_notes_cursor=False)
    if not initialized:
        get_logger().info(f"First poll cycle for '{project_path}': recorded {len(new_mrs_state)} "
                          f"open MRs without triggering reviews")
    if defer_notes_cursor:
        new_cursor = cycle_cursor
    _persist()

    # --- Comment pass: deliver new command comments ---
    notes_scan_failed = False
    for mr in open_mrs:
        iid = str(mr.iid)
        if initialized and iid not in new_mrs_state and iid not in unvisited_mrs_state:
            continue
        prev = mrs_state.get(iid) or {}
        prev_notes_updated = _parse_ts(prev.get("notes_updated_at"))
        saved_notes_scanned = _parse_ts(prev.get("notes_scanned_at"))
        prev_notes_scanned = _not_after_now(saved_notes_scanned, new_cursor) if saved_notes_scanned else None
        # A note can arrive on an earlier MR after that MR was scanned but before a later
        # MR advances the project cursor. Keep an independent high-water mark so that
        # cross-MR timing cannot classify the unseen note as already consumed.
        saved_mr_cursor = _parse_ts(prev.get("notes_cursor"))
        mr_cycle_cursor = _not_after_now(saved_mr_cursor, new_cursor) if saved_mr_cursor else cycle_cursor
        mr_updated = _parse_ts(getattr(mr, "updated_at", None))
        retry_prefix = f"{project_path}:{iid}:"
        has_tracked_failure = any(k.startswith(retry_prefix) for k in retry_budget)
        # GitLab throttles MR touches from notes to once per minute. An unchanged updated_at
        # rules out new comments only after a successful scan beyond that window: a comment can
        # arrive between the last in-window scan and the first opportunity to skip the MR.
        if initialized and prev_notes_updated and prev_notes_scanned and mr_updated \
                and mr_updated <= prev_notes_updated \
                and prev_notes_scanned - mr_updated > _GITLAB_NOTE_TOUCH_THROTTLE \
                and not has_tracked_failure:
            continue
        notes_scanned_at = cycle_now().isoformat()
        try:
            notes = await asyncio.to_thread(_get_mr_notes, mr)
            if notes is None:
                notes_scan_failed = True
                continue
        except Exception as e:
            get_logger().exception(f"Failed to fetch notes for MR {mr.web_url}: {e}")
            notes_scan_failed = True
            continue

        if has_tracked_failure:
            present_retry_ids = {f"{retry_prefix}{note.id}" for note in notes}
            for retry_id in list(retry_budget):
                if retry_id.startswith(retry_prefix) and retry_id not in present_retry_ids:
                    # A deleted note cannot be retried or manually requeued. Drop its state so it
                    # does not force discussion scans on an otherwise idle MR forever.
                    retry_budget.pop(retry_id, None)
                    retry_eyes.pop(retry_id, None)
                    retry_in_flight.discard(retry_id)

        candidates = []
        emoji_scan_failed = False
        for note in notes:
            body = getattr(note, "body", "") or ""
            created = _parse_ts(getattr(note, "created_at", None))
            retry_id = f"{project_path}:{iid}:{note.id}"
            tracked_retry = retry_id in retry_budget
            if retry_id in policy_skips:
                retry_in_flight.discard(retry_id)
                continue
            note_author = getattr(note, "author", None)
            own_note = isinstance(note_author, dict) and note_author.get("id") == our_user_id
            if own_note or not body.strip().startswith("/") or created is None or _is_non_user_note(note) \
                    or (created < mr_cycle_cursor and not tracked_retry):
                # Never fetch award emojis for comments that can never qualify.
                retry_budget.pop(retry_id, None)
                retry_eyes.pop(retry_id, None)
                retry_in_flight.discard(retry_id)
                continue
            own_emojis = await asyncio.to_thread(_own_emoji_names, note, our_user_id)
            if own_emojis is None:
                notes_scan_failed = True
                emoji_scan_failed = True
                break
            eyes_present = _EYES_EMOJI in own_emojis
            # A custom reaction can use the reserved completion name on a failed attempt. The local
            # attempt state takes precedence for tracked notes; successful attempts clear it below.
            attempt_emojis = own_emojis - {_DONE_EMOJI} if tracked_retry else own_emojis
            # Awards do not change note timestamps. Remember seeing eyes on the previous scan so
            # removing that marker can requeue an exhausted failure without retrying reactions-disabled
            # comments forever.
            manually_requeued = (tracked_retry and retry_budget[retry_id] <= 0
                                 and retry_eyes.get(retry_id) is True and not eyes_present)
            if (tracked_retry and retry_budget[retry_id] <= 0
                    and retry_budget[retry_id] != _RETRY_WITHOUT_EYES and not eyes_present
                    and not manually_requeued and retry_eyes.get(retry_id) is not True):
                # Recover when the post-failure marker read or write failed. A marker seen before
                # this scan and removed by an operator takes the manual-requeue path above instead.
                retry_eyes[retry_id] = await asyncio.to_thread(_add_award, note, _EYES_EMOJI)
                eyes_present = retry_eyes[retry_id]
            if _DONE_EMOJI in own_emojis and not tracked_retry:
                retry_budget.pop(retry_id, None)
                retry_eyes.pop(retry_id, None)
                continue
            if not tracked_retry and own_emojis:
                # A custom configured start/outcome reaction is also evidence that another transport
                # already picked this comment up; deduplication must not depend on the name "eyes".
                continue
            if tracked_retry and not manually_requeued:
                retry_eyes[retry_id] = eyes_present
            # Keep an exhausted retry tracked until its command has an outcome. A later
            # emoji-read failure aborts this pass before candidates are dispatched.
            if (not manually_requeued and retry_id not in retry_in_flight
                    and not _should_deliver_note(
                        body, created, attempt_emojis, mr_cycle_cursor, retry_budget.get(retry_id))):
                continue
            if not manually_requeued:
                retry_eyes[retry_id] = eyes_present
            candidates.append((created, note, retry_id))

        if emoji_scan_failed:
            continue
        for _created, note, retry_id in sorted(candidates, key=lambda c: c[0]):
            resuming_attempt = retry_id in retry_in_flight
            is_retry = retry_budget.get(retry_id, 0) > 0
            if resuming_attempt:
                # Its budget was already decremented before the interrupted dispatch.
                get_logger().info(f"Resuming interrupted command comment {note.id} on MR {mr.web_url}")
            elif is_retry:
                retry_budget[retry_id] -= 1
                get_logger().info(f"Retrying failed command comment {note.id} on MR {mr.web_url}")
            else:
                retry_budget[retry_id] = max_retries
            retry_in_flight.add(retry_id)
            # An interruption after pickup must not mistake a removed marker for a comment that
            # never had one. A completed attempt replaces this optimistic value with the observed
            # reactions; an interrupted attempt remains retryable even without a start reaction.
            retry_eyes[retry_id] = True
            # Checkpoint before pickup can leave a remote eyes marker. An interrupted attempt must
            # resume with its remaining budget instead of looking like a foreign handled comment.
            _persist(advance_notes_cursor=False)
            try:
                result = await _dispatch_command_comment(mr, note, project_path)
            except Exception as e:
                get_logger().exception(f"Failed to dispatch command comment {note.id} on MR {mr.web_url}: {e}")
                result = _CommandResult(False)
            if not isinstance(result, _CommandResult):
                result = _CommandResult(result)
            success = result.success
            retry_in_flight.discard(retry_id)
            if success is None:
                # No reaction or retry records this outcome. Persist it separately so
                # an inclusive timestamp cursor does not dispatch the same skip again.
                policy_skips.add(retry_id)
                retry_budget.pop(retry_id, None)
                retry_eyes.pop(retry_id, None)
                _persist(advance_notes_cursor=False)
                continue
            if success:
                # Checkpoint the completed outcome before clearing the pending attempt or writing a
                # best-effort remote marker. An interruption must not rerun an unmarked success.
                policy_skips.add(retry_id)
                retry_budget.pop(retry_id, None)
                retry_eyes.pop(retry_id, None)
                _persist(advance_notes_cursor=False)
                await asyncio.to_thread(_add_award, note, _DONE_EMOJI)
            else:
                # Start reactions are configurable and best-effort. Ensure an exhausted command has
                # the poller's own marker so removing it can requeue the command as documented.
                failure_emojis = await asyncio.to_thread(_own_emoji_names, note, our_user_id)
                if failure_emojis is None:
                    # Unknown is not evidence that an operator removed a previously seen marker.
                    retry_eyes[retry_id] = None
                else:
                    retry_eyes[retry_id] = _EYES_EMOJI in failure_emojis
                    if not retry_eyes[retry_id]:
                        if retry_budget[retry_id] != _RETRY_WITHOUT_EYES:
                            retry_eyes[retry_id] = await asyncio.to_thread(_add_award, note, _EYES_EMOJI)
                        if retry_budget[retry_id] == 0 and not result.eyes_added and not retry_eyes[retry_id]:
                            retry_budget[retry_id] = _RETRY_WITHOUT_EYES
                # Preserve the remaining budget before another command can be interrupted. This
                # partial scan must not advance either cursor past candidates not dispatched yet.
                _persist(advance_notes_cursor=False)
                get_logger().warning(f"Command comment {note.id} on MR {mr.web_url} failed; "
                                     f"{retry_budget[retry_id]} retries remaining. "
                                     "Remove the 'eyes' reaction to re-queue it.")
        new_mrs_state[iid]["notes_updated_at"] = getattr(mr, "updated_at", None)
        new_mrs_state[iid]["notes_scanned_at"] = notes_scanned_at
        # The scan began at this instant. Notes created during it therefore remain at
        # or after the next cursor even when pagination did not include them.
        new_mrs_state[iid]["notes_cursor"] = notes_scanned_at

    if notes_scan_failed:
        # Do not move past comments on an MR that could not be scanned. Successfully
        # processed notes remain deduplicated by their remote award emojis.
        new_cursor = cycle_cursor
    _persist()


async def polling_loop() -> None:
    await asyncio.to_thread(apply_host_settings)
    projects = _polling_projects()
    if not projects:
        raise ValueError("Set gitlab.polling_projects to enable polling")
    gitlab_url = get_settings().get("GITLAB.URL")
    token = get_settings().get("GITLAB.PERSONAL_ACCESS_TOKEN")
    if not gitlab_url or not token:
        raise ValueError("GITLAB.URL and GITLAB.PERSONAL_ACCESS_TOKEN are required for polling")
    get_settings().config.git_provider = "gitlab"
    poll_interval = int(get_settings().get("gitlab.polling_interval", 30))
    if poll_interval <= 0:
        raise ValueError("gitlab.polling_interval must be greater than zero")
    data_dir = get_settings().get("gitlab.polling_data_dir", "/var/lib/pr-agent-poller")
    max_retries = int(get_settings().get("gitlab.polling_max_comment_retries", 2))
    if max_retries < 0:
        raise ValueError("gitlab.polling_max_comment_retries must be non-negative")

    auth_method = get_settings().get("GITLAB.AUTH_TYPE", "oauth_token")
    if auth_method not in ("oauth_token", "private_token"):
        raise ValueError(
            f"Unsupported GITLAB.AUTH_TYPE: '{auth_method}'. Must be 'oauth_token' or 'private_token'."
        )
    ssl_verify = _as_ssl_verify_setting(get_settings().get("GITLAB.SSL_VERIFY", True))
    credentials = {"oauth_token": token} if auth_method == "oauth_token" else {"private_token": token}
    gl = gitlab.Gitlab(
        url=gitlab_url, ssl_verify=ssl_verify, timeout=get_http_request_timeout(), **credentials
    )
    server_clock = _GitLabClock()
    gl.session.hooks["response"].append(server_clock.observe)
    refresh_session_request_timeout(gl)
    await asyncio.to_thread(gl.auth)
    our_user_id = gl.user.id

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # pragma: no cover - non-Unix platforms
            pass

    lock_path = os.path.join(data_dir, "gitlab_polling.lock")
    lock_fd = None
    retry_budget: dict[str, int] = {}
    get_logger().info(f"Starting GitLab polling for projects {projects} (interval {poll_interval}s, "
                      f"state dir {data_dir})")
    try:
        while not stop.is_set():
            if lock_fd is None:
                lock_fd = _try_acquire_lock(lock_path)
                if lock_fd is None:
                    get_logger().info("Another process holds the polling lock; standing by")
                else:
                    get_logger().info(f"Acquired the polling lock (pid {os.getpid()}); active poller")
            if lock_fd is not None:
                for project_path in projects:
                    if stop.is_set():
                        break
                    try:
                        await _poll_project(gl, project_path, data_dir, our_user_id,
                                            retry_budget, max_retries, now=server_clock.now)
                    except Exception as e:
                        get_logger().exception(f"Polling cycle failed for project '{project_path}': {e}")
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_interval)
            except TimeoutError:
                pass
    finally:
        if lock_fd is not None:
            lock_fd.close()
    get_logger().info("GitLab polling stopped")


async def _health_app(scope, receive, send):
    """Minimal ASGI health endpoint: GET / -> {"status": "ok"}."""
    if scope["type"] != "http":
        return
    await receive()
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [[b"content-type", b"application/json"]],
    })
    await send({
        "type": "http.response.body",
        "body": b'{"status": "ok"}',
    })


def start_health_server(host: str = "0.0.0.0", port: int | None = None) -> None:
    """Start a lightweight HTTP health endpoint in a daemon thread.

    Provides GET / -> 200 OK {"status": "ok"} for health checks. The poller
    has no HTTP surface of its own.
    """
    port = port if port is not None else int(os.environ.get("PORT") or 3000)
    config = uvicorn.Config(_health_app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()


if __name__ == "__main__":
    start_health_server()
    asyncio.run(polling_loop())

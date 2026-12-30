"""Compute a complete merge-request change in an isolated, bare Git repository."""

import asyncio
import subprocess
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from git import Repo, Submodule

from pr_agent.algo.file_filter import filter_ignored_with_status
from pr_agent.algo.git_patch_processing import count_patch_lines
from pr_agent.algo.language_handler import partition_files_by_language_filter
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.git_providers.git_provider import (
    _URL_USERINFO_RE,
    LocalReviewBranches,
    get_git_ssl_env,
)
from pr_agent.log import get_logger


class LocalReviewDiffError(RuntimeError):
    """A local source-to-target comparison could not be completed safely."""


def _tool_limit(value, *, default: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("limit must be an integer")
    try:
        limit = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("limit must be an integer") from error
    if limit < 1:
        raise ValueError("limit must be positive")
    return min(limit, maximum)


def _repo_prefix(value) -> str:
    if value is None or value == "":
        return ""
    if not isinstance(value, str) or "\x00" in value or value.startswith("/"):
        raise ValueError("path_prefix must be a repository-relative path")
    path = value.rstrip("/")
    if not path or any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError("path_prefix must be a repository-relative path")
    return path


@dataclass
class LocalReviewDiff:
    repo: Repo
    all_files: list[FilePatchInfo]
    files: list[FilePatchInfo]
    filtered_file_names: list[str]
    source_sha: str
    target_sha: str
    base_sha: str


class LocalReviewProvider:
    """Delegate publication and metadata to a provider, but serve its diff locally."""

    def __init__(self, provider, local_diff: LocalReviewDiff):
        self._provider = provider
        self._local_diff = local_diff
        self.diff_files = local_diff.files
        self._closed = False
        # Publishers also read cached provider state directly. Pin it for this scope so no
        # inline, verdict, or guarded-approval path can fall back to another revision.
        previous_revision = getattr(provider, "_pr_revision_loaded", None)
        revision_metadata = previous_revision[2:] if isinstance(previous_revision, tuple) else ()
        pinned_state = {
            "diff_files": local_diff.files,
            "filtered_diff_file_names": local_diff.filtered_file_names,
            "_diff_head_sha": local_diff.source_sha,
            "_cleanup_diff_start_sha": local_diff.target_sha,
            # GitLab diff_refs do not advance on target-only pushes; guarded actions must read the live ref.
            "_cleanup_verify_live_target": True,
            # GitHub approval compares live refs with these exact local source and target revisions.
            "_pr_revision_loaded": (local_diff.source_sha, local_diff.target_sha, *revision_metadata),
            "_approval_verify_live_target": True,
            # Azure rebuilds its path map from the pinned files rather than reusing another revision's cache.
            "_diff_path_map": None,
            # GitLab anchors inline notes on the exact hosted diff version represented by this local scope.
            "_diff_mr_refs": {
                "base_sha": local_diff.base_sha,
                "start_sha": local_diff.target_sha,
                "head_sha": local_diff.source_sha,
            },
            "_commit_diff_refs": None,
        }
        self._previous_provider_state = {
            name: (name in vars(provider), vars(provider).get(name)) for name in pinned_state
        }
        vars(provider).update(pinned_state)
        self._had_diff_override = "get_diff_files" in vars(provider)
        self._previous_diff_method = vars(provider).get("get_diff_files")
        provider.get_diff_files = self.get_diff_files
        # GitPython's persistent cat-file process is not thread-safe. Agent tools may
        # request several files concurrently, so serialize all object-store access.
        self._git_read_lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self._provider, name)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._had_diff_override:
            self._provider.get_diff_files = self._previous_diff_method
        else:
            vars(self._provider).pop("get_diff_files", None)
        for name, (existed, value) in self._previous_provider_state.items():
            if existed:
                vars(self._provider)[name] = value
            else:
                vars(self._provider).pop(name, None)
        self._local_diff.repo.close()

    def get_diff_files(self) -> list[FilePatchInfo]:
        return self._local_diff.files

    def get_verdict_diff_files(self) -> list[FilePatchInfo] | None:
        if any(file.content_fetch_failed for file in self._local_diff.all_files):
            return None
        return self._local_diff.all_files

    def get_files(self) -> list[str]:
        return [file.filename for file in self._local_diff.all_files]

    def get_pr_file_paths(self) -> list[FilePatchInfo]:
        return self._local_diff.all_files

    def get_num_of_files(self) -> int:
        return len(self._local_diff.all_files)

    def get_filtered_diff_file_names(self) -> list[str]:
        return self._local_diff.filtered_file_names

    def _revision_sha(self, revision: str) -> str:
        if revision == "source":
            return self._local_diff.source_sha
        if revision == "target":
            return self._local_diff.target_sha
        raise ValueError("revision must be 'source' or 'target'")

    def list_files(self, revision: str = "source", path_prefix: str = "", limit: int = 200) -> dict:
        sha = self._revision_sha(revision)
        prefix = _repo_prefix(path_prefix)
        limit = _tool_limit(limit, default=200, maximum=1000)
        args = [
            "--git-dir", self._local_diff.repo.git_dir,
            "ls-tree", "-r", "-z", "--name-only", "--full-tree", sha,
        ]
        files = [
            filename for filename in _run_git(args).split("\0")
            if filename and (not prefix or filename.startswith(prefix))
        ]
        return {
            "files": files[:limit],
            "total": len(files),
            "truncated": len(files) > limit,
            "revision": revision,
        }

    def search_files(
        self, query: str, revision: str = "source", path_prefix: str = "", limit: int = 20
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > 200:
            raise ValueError("query must be at most 200 characters")
        sha = self._revision_sha(revision)
        prefix = _repo_prefix(path_prefix)
        limit = _tool_limit(limit, default=20, maximum=50)
        try:
            candidates = self._provider.search_repository_files(
                query=query,
                revision=revision,
                sha=sha,
                path_prefix=prefix,
                limit=min(limit * 4, 100),
            )
        except ValueError:
            raise
        except Exception as error:
            get_logger().warning(
                f"Repository search failed for {self._local_diff.source_sha}: {type(error).__name__}"
            )
            raise ValueError(f"Repository search failed: {type(error).__name__}") from error

        results = []
        seen = set()
        needle = query.casefold()
        for candidate in candidates or ():
            path = candidate.get("path") if isinstance(candidate, dict) else None
            if not isinstance(path, str):
                continue
            path = path.lstrip("/")
            if not path or path in seen:
                continue
            if prefix and not path.startswith(prefix):
                continue
            try:
                content = self._read_file(sha, path)
            except (ValueError, TypeError):
                continue
            folded_content = content.casefold()
            match = folded_content.find(needle)
            if match < 0:
                continue
            if len(folded_content) != len(content):
                # Casefolding can expand characters (for example, ß to ss); restore the source offset.
                folded_offset = 0
                for source_offset, character in enumerate(content):
                    next_offset = folded_offset + len(character.casefold())
                    if folded_offset <= match < next_offset:
                        match = source_offset
                        break
                    folded_offset = next_offset
            seen.add(path)
            line_number = content.count("\n", 0, match) + 1
            line_start = content.rfind("\n", 0, match) + 1
            line_end = content.find("\n", match)
            snippet = content[line_start:line_end if line_end >= 0 else None].strip()
            results.append({
                "path": path,
                "line": line_number,
                "snippet": snippet[:240],
            })
            if len(results) >= limit:
                break
        return results

    def get_pr_head_sha(self) -> str:
        return self._local_diff.source_sha

    def list_changed_files(self) -> list[str]:
        return [file.filename for file in self._local_diff.files]

    def read_source_file(self, path: str) -> str:
        return self._read_file(self._local_diff.source_sha, path)

    def read_target_file(self, path: str) -> str:
        return self._read_file(self._local_diff.target_sha, path)

    def _read_file(self, revision: str, path: str) -> str:
        if not isinstance(path, str) or not path or path.startswith("/") or "\x00" in path:
            raise ValueError("File path must be a non-empty repository-relative path")
        candidate = FilePatchInfo(base_file="", head_file="", patch="", filename=path)
        reviewable, ignore_complete = filter_ignored_with_status([candidate], platform="local")
        if ignore_complete:
            reviewable, _filtered_names = partition_files_by_language_filter(reviewable)
        if not reviewable:
            raise ValueError(f"Repository path is excluded from review: {path}")
        try:
            with self._git_read_lock:
                blob = self._local_diff.repo.commit(revision).tree / path
                if blob.mode == Submodule.k_default_mode:
                    return "This path is a submodule; its contents are not stored in this repository."
                if blob.type != "blob":
                    raise ValueError("Repository path is not a file")
                return blob.data_stream.read().decode("utf-8")
        except (KeyError, ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"Could not read UTF-8 repository file: {path}") from error


def _run_git(args: list[str], *, env: dict[str, str] | None = None) -> str:
    """Run Git without a shell and never include stderr in a public exception."""
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            env=env,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LocalReviewDiffError(f"Local Git {args[0]} failed") from error
    # NUL delimiters preserve unusual filenames; bytes avoid universal-newline rewriting of CR.
    return result.stdout.decode("utf-8")


def _credential_safe_remote(provider, repo_url: str) -> tuple[str, dict[str, str]]:
    """Remove URL credentials and carry them only in this command's environment."""
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise LocalReviewDiffError("The provider did not supply a repository URL")
    prepared_url = provider._prepare_clone_url_with_token(repo_url)
    if not prepared_url:
        raise LocalReviewDiffError("The provider could not authenticate the local comparison")
    clean_url = _URL_USERINFO_RE.sub(lambda match: match.group("scheme"), prepared_url)
    try:
        env = get_git_ssl_env()
    except Exception as error:
        raise LocalReviewDiffError("Could not prepare the local Git environment") from error
    env = {
        **env,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
    }
    authorization = provider._get_clone_authorization_header(prepared_url)
    if authorization:
        parsed = urlsplit(clean_url)
        origin = f"{parsed.scheme}://{parsed.netloc}/"
        count = int(env.get("GIT_CONFIG_COUNT", "0"))
        env.update({
            f"GIT_CONFIG_KEY_{count}": f"http.{origin}.extraHeader",
            f"GIT_CONFIG_VALUE_{count}": authorization,
            # Git reapplies extra headers after redirects regardless of their URL scope.
            f"GIT_CONFIG_KEY_{count + 1}": "http.followRedirects",
            f"GIT_CONFIG_VALUE_{count + 1}": "false",
            "GIT_CONFIG_COUNT": str(count + 2),
        })
    return clean_url, env


def _read_diff_side(blob) -> str:
    if blob is None or blob.mode == Submodule.k_default_mode:
        return ""
    return blob.data_stream.read().decode("utf-8")


def _merge_git_environments(environments: list[dict[str, str]]) -> dict[str, str]:
    """Retain URL-scoped credentials for every promisor used by lazy blob fetches."""
    merged = {
        name: value
        for name, value in environments[0].items()
        if not name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_", "GIT_CONFIG_COUNT"))
    }
    config = []
    seen = set()
    for env in environments:
        for index in range(int(env.get("GIT_CONFIG_COUNT", "0"))):
            entry = (env[f"GIT_CONFIG_KEY_{index}"], env[f"GIT_CONFIG_VALUE_{index}"])
            if entry not in seen:
                seen.add(entry)
                config.append(entry)
    for index, (key, value) in enumerate(config):
        merged[f"GIT_CONFIG_KEY_{index}"] = key
        merged[f"GIT_CONFIG_VALUE_{index}"] = value
    merged["GIT_CONFIG_COUNT"] = str(len(config))
    return merged


def _diff_files(repo: Repo, source_sha: str, target_sha: str) -> tuple[list[FilePatchInfo], str]:
    source = repo.commit(source_sha)
    target = repo.commit(target_sha)
    merge_bases = repo.merge_base(source, target)
    if not merge_bases:
        raise LocalReviewDiffError("No merge base exists between the source and target branches")
    base = merge_bases[0]
    diff_files = []
    for item in source.diff(base, create_patch=True, R=True):
        filename = item.b_path or item.a_path
        old_filename = None if item.a_path == item.b_path else item.a_path
        edit_type = EDIT_TYPE.MODIFIED
        if item.new_file:
            edit_type = EDIT_TYPE.ADDED
        elif item.deleted_file:
            edit_type = EDIT_TYPE.DELETED
        elif item.renamed_file:
            edit_type = EDIT_TYPE.RENAMED
        try:
            a_blob, b_blob = item.a_blob, item.b_blob
            # create_patch drops both blob references for a 100% rename; they are not empty files.
            if item.renamed_file:
                a_blob = a_blob or base.tree / item.a_path
                b_blob = b_blob or source.tree / item.b_path
            base_file = _read_diff_side(a_blob)
            head_file = _read_diff_side(b_blob)
            patch = item.diff.decode("utf-8")
        except UnicodeDecodeError:
            get_logger().warning(f"Could not decode non-UTF-8 file in local review diff: {filename!r}")
            diff_files.append(FilePatchInfo("", "", "", filename, edit_type=edit_type,
                                            old_filename=old_filename, content_fetch_failed=True))
            continue
        num_plus_lines, num_minus_lines = count_patch_lines(patch)
        diff_files.append(FilePatchInfo(
            base_file=base_file,
            head_file=head_file,
            patch=patch,
            filename=filename,
            num_plus_lines=num_plus_lines,
            num_minus_lines=num_minus_lines,
            edit_type=edit_type,
            old_filename=old_filename,
        ))
    return diff_files, base.hexsha


def build_local_review_diff(provider, branches: LocalReviewBranches, directory: Path) -> LocalReviewDiff:
    """Fetch two refs and materialize their merge-base diff without a checkout."""
    repo_path = directory / "repository.git"
    _run_git(["init", "--bare", "--quiet", str(repo_path)])

    remotes = {}
    environments = {}
    for role, repo_url in (("source", branches.source_repository_url),
                           ("target", branches.target_repository_url)):
        clean_url, env = _credential_safe_remote(provider, repo_url)
        remote = next((name for name, url in remotes.items() if url == clean_url), role)
        if remote not in remotes:
            _run_git(["--git-dir", str(repo_path), "remote", "add", remote, clean_url])
            remotes[remote] = clean_url
        environments[role] = (remote, env)

    for role, branch in (("source", branches.source_branch), ("target", branches.target_branch)):
        if not isinstance(branch, str) or not branch or branch.startswith("-"):
            raise LocalReviewDiffError(f"Invalid {role} branch")
        remote, env = environments[role]
        ref = f"refs/pr-agent/{role}"
        _run_git(["check-ref-format", f"refs/heads/{branch}"])
        _run_git([
            "--git-dir", str(repo_path), "fetch", "--no-tags", "--filter=blob:none", remote,
            f"+refs/heads/{branch}:{ref}",
        ], env=env)

    repo = Repo(repo_path)
    try:
        # GitPython's persistent cat-file readers inherit the environment when they start.
        # Install credentials before resolving any object so partial clones can fetch blobs lazily.
        repo.git.update_environment(**_merge_git_environments([env for _remote, env in environments.values()]))
        source_sha = repo.commit("refs/pr-agent/source").hexsha
        target_sha = repo.commit("refs/pr-agent/target").hexsha
        for role, actual, expected in (
            ("source", source_sha, branches.expected_source_sha),
            ("target", target_sha, branches.expected_target_sha),
        ):
            if expected and actual != expected:
                raise LocalReviewDiffError(f"The {role} branch changed while preparing the review; retry the review")
        all_files, base_sha = _diff_files(repo, source_sha, target_sha)
        files, ignore_complete = filter_ignored_with_status(all_files, platform="local")
        if ignore_complete:
            files, filtered_names = partition_files_by_language_filter(files)
        else:
            filtered_names = []
        return LocalReviewDiff(repo, all_files, files, filtered_names, source_sha, target_sha, base_sha)
    except Exception:
        repo.close()
        raise


@asynccontextmanager
async def local_review_provider(provider) -> AsyncIterator[LocalReviewProvider]:
    """Keep temporary Git metadata alive only for one deepagents review."""
    branches = await asyncio.to_thread(provider.get_local_review_branches)
    temporary = tempfile.TemporaryDirectory(prefix="pr-agent-deepagents-")
    build_task = asyncio.create_task(
        asyncio.to_thread(build_local_review_diff, provider, branches, Path(temporary.name))
    )
    defer_cleanup = False
    try:
        try:
            local_diff = await asyncio.shield(build_task)
        except asyncio.CancelledError:
            # Cancelling to_thread does not stop its worker. Let it finish before deleting
            # its repository, and close a diff whose result would otherwise be discarded.
            defer_cleanup = True

            def cleanup(completed):
                try:
                    try:
                        completed_diff = completed.result()
                    except (Exception, asyncio.CancelledError):
                        pass
                    else:
                        completed_diff.repo.close()
                finally:
                    temporary.cleanup()

            build_task.add_done_callback(cleanup)
            raise
        review_provider = LocalReviewProvider(provider, local_diff)
        try:
            yield review_provider
        finally:
            review_provider.close()
    finally:
        if not defer_cleanup:
            temporary.cleanup()

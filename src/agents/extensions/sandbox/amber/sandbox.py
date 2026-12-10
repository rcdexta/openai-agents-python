"""
Amber sandbox implementation.

Amber runs each sandbox as a Firecracker microVM. This module provides an Amber-backed sandbox
client and session built on `AsyncAmberClient` from the `amber-sandbox` package.

`AmberSandboxClient` reads its API key from the `api_key` argument or the `AMBER_API_KEY`
environment variable and raises a configuration error when neither is set. It never falls back to
the Amber SDK's interactive browser login.

Example:

    from agents.extensions.sandbox import AmberSandboxClient, AmberSandboxClientOptions
    from agents.run_config import SandboxRunConfig

    sandbox = SandboxRunConfig(
        client=AmberSandboxClient(),
        options=AmberSandboxClientOptions(size="s"),
    )

The `amber-sandbox` dependency is optional, so package-level exports guard imports of this module.
Within this module, Amber SDK imports are lazy so users without the package can still import it.

Amber runs commands as its unprivileged `agent` user, which cannot create directories at `/`. When
the manifest uses the core default root `/workspace`, this backend uses `/home/agent/workspace`
instead.

This backend intentionally supports a narrow lifecycle. Sessions delete their box on shutdown and
resume by reattaching to the same box when it still exists, or by creating a replacement box and
restoring the workspace from the session snapshot. It has no PTY, exposed-port, mount, native
snapshot, or manifest user and group support.
"""

from __future__ import annotations

import io
import logging
import os
import shlex
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

from ....logger import log_tool_action_warning
from ....sandbox._mount_security import redact_mount_error_data
from ....sandbox.errors import (
    ConfigurationError,
    ErrorCode,
    ExecFailureError,
    ExecTimeoutError,
    ExecTransportError,
    MountConfigError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceStartError,
    WorkspaceWriteTypeError,
)
from ....sandbox.manifest import Manifest
from ....sandbox.session import SandboxSession, SandboxSessionState
from ....sandbox.session.base_sandbox_session import BaseSandboxSession
from ....sandbox.session.dependencies import Dependencies
from ....sandbox.session.manager import Instrumentation
from ....sandbox.session.runtime_helpers import RESOLVE_WORKSPACE_PATH_HELPER, RuntimeHelperScript
from ....sandbox.session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from ....sandbox.session.tar_workspace import shell_tar_exclude_args
from ....sandbox.session.utils import _safe_decode
from ....sandbox.snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from ....sandbox.types import ExecResult, User
from ....sandbox.util.tar_utils import UnsafeTarMemberError, validate_tar_bytes
from ....sandbox.workspace_paths import (
    coerce_posix_path,
    posix_path_as_path,
    posix_path_for_error,
    sandbox_path_str,
)

AmberNetwork = Literal["none", "trusted", "public"]

DEFAULT_AMBER_WORKSPACE_ROOT = "/home/agent/workspace"
_CORE_DEFAULT_MANIFEST_ROOT = cast(str, Manifest.model_fields["root"].default)

_AMBER_API_KEY_ENV = "AMBER_API_KEY"
# Amber reports these states for a box that is gone or going away. Sleeping and cold boxes wake on
# their next call, so they still count as running.
_TERMINAL_BOX_STATES = frozenset({"deleting", "deleted", "lost"})
# Amber rejects non-positive command timeouts, while a model may ask for a zero yield time.
_MIN_EXEC_TIMEOUT_S = 0.001
_WORKSPACE_ROOT_TIMEOUT_S = 30.0
_WORKSPACE_ARCHIVE_TIMEOUT_S = 300.0
_BOUNDED_READ_TIMEOUT_S = 30.0

logger = logging.getLogger(__name__)


def _import_amber_sdk() -> Any:
    """Lazily import the Amber SDK, raising a clear error if it is missing."""
    try:
        import amber_sandbox
    except ImportError as e:
        raise ImportError(
            "AmberSandboxClient requires the optional `amber-sandbox` package.\n"
            "Install `amber-sandbox>=0.2.1,<0.3` before using this sandbox backend."
        ) from e
    return amber_sandbox


def _amber_exception_types(*names: str) -> tuple[type[BaseException], ...]:
    """Best-effort import of Amber exception classes by name."""
    try:
        import amber_sandbox
    except Exception:
        return ()

    exceptions: list[type[BaseException]] = []
    for name in names:
        value = getattr(amber_sandbox, name, None)
        if isinstance(value, type) and issubclass(value, BaseException):
            exceptions.append(value)
    return tuple(exceptions)


def _amber_error_context(error: BaseException) -> tuple[dict[str, object], bool | None]:
    """Describe an Amber error without its message, which can name Amber infrastructure."""

    context: dict[str, object] = {"backend": "amber", "provider_error": type(error).__name__}
    retryable: bool | None = None
    api_error_types = _amber_exception_types("AmberApiError")
    if api_error_types and isinstance(error, api_error_types):
        status = getattr(error, "status", None)
        if isinstance(status, int) and not isinstance(status, bool):
            context["http_status"] = status
        code = getattr(error, "code", None)
        if isinstance(code, str) and code:
            context["provider_error_code"] = code
        flag = getattr(error, "retryable", None)
        if isinstance(flag, bool):
            retryable = flag
    else:
        config_error_types = _amber_exception_types("AmberConfigError")
        if config_error_types and isinstance(error, config_error_types):
            retryable = False
    return context, retryable


def _amber_exec_error(
    error: BaseException,
    *,
    command: Sequence[str | Path],
    timeout: float | None,
) -> ExecFailureError:
    context, retryable = _amber_error_context(error)
    timeout_error_types = _amber_exception_types("AmberTimeoutError")
    if timeout_error_types and isinstance(error, timeout_error_types):
        return ExecTimeoutError(command=command, timeout_s=timeout, context=context, cause=error)
    return ExecTransportError(
        command=command,
        context=context,
        cause=error,
        message=f"Amber exec failed: {type(error).__name__}",
        retryable=retryable,
    )


def _box_is_live(box: Any) -> bool:
    info = getattr(box, "info", box)
    return getattr(info, "state", None) not in _TERMINAL_BOX_STATES


def _resolve_manifest_root(manifest: Manifest | None) -> Manifest:
    # The default `agent` user cannot create the core default root at `/`, so use a root under
    # its home instead. An explicitly chosen non-default root is kept.
    if manifest is None:
        return Manifest(root=DEFAULT_AMBER_WORKSPACE_ROOT)
    if manifest.root == _CORE_DEFAULT_MANIFEST_ROOT:
        return manifest.model_copy(update={"root": DEFAULT_AMBER_WORKSPACE_ROOT})
    return manifest


def _reject_unsupported_manifest(manifest: Manifest) -> None:
    """Reject manifest features Amber cannot provide before any box is created."""
    if manifest.mount_targets():
        raise MountConfigError(
            message="Amber sandboxes do not support manifest mounts",
            context={"backend": "amber"},
        )
    # Creating accounts needs root, and Amber runs every command as an unprivileged user.
    if manifest.users or manifest.groups:
        raise ConfigurationError(
            message="Amber sandboxes do not support manifest users or groups",
            error_code=ErrorCode.SANDBOX_CONFIG_INVALID,
            op="start",
            context={"backend": "amber", "reason": "manifest_accounts_unsupported"},
        )


def _create_kwargs(
    *,
    size: str | None,
    network: AmberNetwork | None,
    allow_hosts: tuple[str, ...] | None,
    template: str | None,
    ttl_seconds: int | None,
) -> dict[str, object]:
    # Omit unset values so the Amber SDK defaults apply. In particular, `ttl_seconds=None` asks
    # Amber for a box with no lease, while omitting it keeps the SDK's default lease. An omitted
    # `network` keeps Amber's default, which blocks public internet egress; an explicit "none" is
    # accepted only by Amber hosts that support that mode.
    kwargs: dict[str, object] = {}
    if size is not None:
        kwargs["size"] = size
    if network is not None:
        kwargs["network"] = network
    if allow_hosts is not None:
        kwargs["allow_hosts"] = list(allow_hosts)
    if template is not None:
        kwargs["template"] = template
    if ttl_seconds is not None:
        kwargs["ttl_seconds"] = ttl_seconds
    return kwargs


class AmberSandboxClientOptions(BaseSandboxClientOptions):
    """Client options for the Amber sandbox.

    Every option defaults to `None`, which leaves the Amber default in place: the smallest size,
    Amber's default network mode (no public internet egress), no extra allowed hosts, the size's
    template, and the SDK's default lease. Set `network` to `"none"`, `"trusted"`, or `"public"`
    to choose a mode explicitly.

    `ttl_seconds` is the box's lease: Amber deletes the box that many seconds after it is created
    (3600 seconds by default). This client never renews the lease, so set it longer than the
    longest run, including any resume, that should keep the same box.
    """

    type: Literal["amber"] = "amber"
    size: str | None = None
    network: AmberNetwork | None = None
    allow_hosts: tuple[str, ...] | None = None
    template: str | None = None
    ttl_seconds: int | None = None

    def __init__(
        self,
        size: str | None = None,
        network: AmberNetwork | None = None,
        allow_hosts: tuple[str, ...] | None = None,
        template: str | None = None,
        ttl_seconds: int | None = None,
        *,
        type: Literal["amber"] = "amber",
    ) -> None:
        super().__init__(
            type=type,
            size=size,
            network=network,
            allow_hosts=allow_hosts,
            template=template,
            ttl_seconds=ttl_seconds,
        )


class AmberSandboxSessionState(SandboxSessionState):
    """Serializable state for an Amber-backed session.

    It holds the box ID and the non-secret create options needed to recreate an equivalent box.
    It never holds the API key or Amber connection details.
    """

    type: Literal["amber"] = "amber"
    box_id: str
    size: str | None = None
    network: AmberNetwork | None = None
    allow_hosts: tuple[str, ...] | None = None
    template: str | None = None
    ttl_seconds: int | None = None


class AmberSandboxSession(BaseSandboxSession):
    """Amber-backed sandbox session implementation."""

    state: AmberSandboxSessionState
    _sandbox: Any
    _workspace_root_ready: bool
    _box_deleted: bool

    def __init__(self, *, state: AmberSandboxSessionState, sandbox: Any) -> None:
        self.state = state
        self._sandbox = sandbox
        self._workspace_root_ready = state.workspace_root_ready
        self._box_deleted = False

    @classmethod
    def from_state(
        cls,
        state: AmberSandboxSessionState,
        *,
        sandbox: Any,
    ) -> AmberSandboxSession:
        return cls(state=state, sandbox=sandbox)

    @property
    def box_id(self) -> str:
        return self.state.box_id

    async def _validate_path_access(self, path: Path | str, *, for_write: bool = False) -> Path:
        return await self._validate_remote_path_access(path, for_write=for_write)

    def _runtime_helpers(self) -> tuple[RuntimeHelperScript, ...]:
        return (RESOLVE_WORKSPACE_PATH_HELPER,)

    def _current_runtime_helper_cache_key(self) -> object | None:
        return self.state.box_id

    async def _run(
        self,
        argv: list[str],
        *,
        command: Sequence[str | Path],
        timeout: float | None,
        cwd: str | None,
        user: str | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        envs = await self.state.manifest.environment.resolve()
        amber_timeout = None if timeout is None else max(timeout, _MIN_EXEC_TIMEOUT_S)
        try:
            result = await self._sandbox.exec(
                argv,
                cwd=cwd,
                env=envs or None,
                user=user,
                stdin=stdin,
                timeout=amber_timeout,
            )
        except Exception as e:
            raise _amber_exec_error(e, command=command, timeout=timeout) from e
        if result.timed_out:
            raise ExecTimeoutError(command=command, timeout_s=timeout, context={"backend": "amber"})
        # Amber leaves `exit_code` unset for a signal; `returncode` maps that to 128 + signal.
        return ExecResult(
            stdout=bytes(result.stdout),
            stderr=bytes(result.stderr),
            exit_code=result.returncode,
        )

    async def _exec_internal(
        self,
        *command: str | Path,
        timeout: float | None = None,
    ) -> ExecResult:
        argv = [str(c) for c in command]
        user: str | None = None
        # `sudo` cannot run in an Amber box, so map the `sudo -u <user> --` prefix that
        # `BaseSandboxSession.exec` adds to Amber's own per-command user.
        if len(argv) >= 4 and argv[0] == "sudo" and argv[1] == "-u" and argv[3] == "--":
            user = argv[2]
            argv = argv[4:]
        cwd = sandbox_path_str(self._workspace_root_path()) if self._workspace_root_ready else None
        return await self._run(argv, command=command, timeout=timeout, cwd=cwd, user=user)

    async def _prepare_backend_workspace(self) -> None:
        root = self._workspace_root_path()
        command = ("mkdir", "-p", "--", sandbox_path_str(root))
        try:
            result = await self._run(
                list(command), command=command, timeout=_WORKSPACE_ROOT_TIMEOUT_S, cwd="/"
            )
        except ExecFailureError as e:
            raise WorkspaceStartError(
                path=posix_path_for_error(root),
                context={"backend": "amber", "reason": "workspace_root_setup_failed"},
                cause=e,
            ) from e
        if not result.ok():
            raise WorkspaceStartError(
                path=posix_path_for_error(root),
                context={
                    "backend": "amber",
                    "reason": "workspace_root_nonzero_exit",
                    "exit_code": result.exit_code,
                    "stderr": _safe_decode(result.stderr, max_chars=4096),
                },
            )
        self._workspace_root_ready = True

    def _mark_workspace_root_ready_from_probe(self) -> None:
        super()._mark_workspace_root_ready_from_probe()
        self._workspace_root_ready = True

    async def _shutdown_backend(self) -> None:
        if self._box_deleted:
            return
        not_found_types = _amber_exception_types("AmberNotFoundError")
        try:
            await self._sandbox.delete()
        except Exception as e:
            if not_found_types and isinstance(e, not_found_types):
                self._box_deleted = True
                return
            log_tool_action_warning(
                logger,
                "Failed to delete Amber sandbox on shutdown.",
                e,
                diagnostic_extra=lambda: {"box_id": self.state.box_id},
            )
            return
        self._box_deleted = True

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        error_path = posix_path_as_path(coerce_posix_path(path))
        workspace_path = await self._validate_path_access(path)
        path_arg = sandbox_path_str(workspace_path)
        try:
            result = await self.exec("cat", "--", path_arg, shell=False, user=user)
        except ExecFailureError as e:
            raise WorkspaceArchiveReadError(path=error_path, cause=e) from e
        if not result.ok():
            await self._raise_read_error_from_exec(
                path=error_path,
                workspace_path=workspace_path,
                command=("cat", "--", path_arg),
                result=result,
                user=user,
            )
        return io.BytesIO(result.stdout)

    async def _read_bounded(self, path: Path, *, max_bytes: int) -> bytes:
        workspace_path = await self._validate_path_access(path)
        # Restrict this internal read to image-owned utilities, independent of manifest PATH.
        result = await self.exec(
            "/bin/sh",
            "-c",
            "PATH=/usr/bin:/bin; export PATH; "
            '[ -e "$1" ] || exit 44; [ -f "$1" ] || exit 45; head -c "$2" < "$1"',
            "sh",
            sandbox_path_str(workspace_path),
            str(max_bytes),
            shell=False,
            timeout=_BOUNDED_READ_TIMEOUT_S,
        )
        if result.exit_code == 44:
            raise WorkspaceReadNotFoundError(path=path)
        if not result.ok():
            raise WorkspaceArchiveReadError(path=path)
        return result.stdout

    async def write(
        self,
        path: Path,
        data: io.IOBase,
        *,
        user: str | User | None = None,
    ) -> None:
        error_path = posix_path_as_path(coerce_posix_path(path))
        payload = data.read()
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        if not isinstance(payload, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=error_path, actual_type=type(payload).__name__)

        if user is not None:
            workspace_path = await self._check_write_with_exec(path, user=user)
        else:
            workspace_path = await self._validate_path_access(path, for_write=True)
        user_name = user.name if isinstance(user, User) else user
        # Amber's copy-in does not create missing parent directories.
        mkdir_command = ("mkdir", "-p", "--", sandbox_path_str(workspace_path.parent))
        try:
            mkdir_result = await self._run(
                list(mkdir_command),
                command=mkdir_command,
                timeout=_WORKSPACE_ROOT_TIMEOUT_S,
                cwd="/",
                user=user_name,
            )
        except ExecFailureError as e:
            raise WorkspaceArchiveWriteError(
                path=workspace_path, context={"backend": "amber"}, cause=e
            ) from e
        if not mkdir_result.ok():
            raise WorkspaceArchiveWriteError(
                path=workspace_path,
                context={
                    "backend": "amber",
                    "reason": "parent_mkdir_failed",
                    "exit_code": mkdir_result.exit_code,
                    "stderr": _safe_decode(mkdir_result.stderr, max_chars=4096),
                },
            )
        try:
            await self._sandbox.upload_bytes(
                sandbox_path_str(workspace_path), bytes(payload), user=user_name
            )
        except Exception as e:
            context, retryable = _amber_error_context(e)
            raise WorkspaceArchiveWriteError(
                path=workspace_path, context=context, cause=e, retryable=retryable
            ) from e

    async def running(self) -> bool:
        if not self._workspace_root_ready or self._box_deleted:
            return False
        not_found_types = _amber_exception_types("AmberNotFoundError")
        try:
            info = await self._sandbox.refresh()
        except Exception as e:
            # Report a stopped box only when Amber confirms it is gone. The runner restarts a
            # session that is not running, which would overwrite the live workspace after a
            # transient lookup failure; the next operation reports such a failure instead.
            return not (not_found_types and isinstance(e, not_found_types))
        return _box_is_live(info)

    async def persist_workspace(self) -> io.IOBase:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)
        excludes = " ".join(shell_tar_exclude_args(self._persist_workspace_skip_relpaths()))
        tar_cmd = f"tar {excludes} -C {shlex.quote(sandbox_path_str(root))} -cf - ."
        command = ("sh", "-c", tar_cmd)
        try:
            result = await self._run(
                list(command), command=command, timeout=_WORKSPACE_ARCHIVE_TIMEOUT_S, cwd="/"
            )
        except ExecFailureError as e:
            raise WorkspaceArchiveReadError(
                path=error_root, context={"backend": "amber"}, cause=e
            ) from e
        if not result.ok():
            raise WorkspaceArchiveReadError(
                path=error_root,
                context={
                    "backend": "amber",
                    "reason": "snapshot_nonzero_exit",
                    "exit_code": result.exit_code,
                    "stderr": _safe_decode(result.stderr, max_chars=4096),
                },
                retryable=False,
            )
        return io.BytesIO(result.stdout)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)
        raw = data.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not isinstance(raw, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=error_root, actual_type=type(raw).__name__)

        try:
            validate_tar_bytes(bytes(raw), allow_external_symlink_targets=False)
        except UnsafeTarMemberError as e:
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={
                    "reason": "unsafe_or_invalid_tar",
                    "member": e.member,
                    "detail": str(e),
                },
                cause=e,
            ) from e

        quoted_root = shlex.quote(sandbox_path_str(root))
        command = ("sh", "-c", f"mkdir -p -- {quoted_root} && tar -C {quoted_root} -xf -")
        try:
            result = await self._run(
                list(command),
                command=command,
                timeout=_WORKSPACE_ARCHIVE_TIMEOUT_S,
                cwd="/",
                stdin=bytes(raw),
            )
        except ExecFailureError as e:
            raise WorkspaceArchiveWriteError(
                path=error_root, context={"backend": "amber"}, cause=e
            ) from e
        if not result.ok():
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={
                    "backend": "amber",
                    "reason": "hydrate_nonzero_exit",
                    "exit_code": result.exit_code,
                    "stderr": _safe_decode(result.stderr, max_chars=4096),
                },
            )
        self._workspace_root_ready = True


class AmberSandboxClient(BaseSandboxClient[AmberSandboxClientOptions]):
    """Amber sandbox client managing box lifecycle through `AsyncAmberClient`.

    Call `close()`, or use the client as an async context manager, to release its pooled
    connections.
    """

    backend_id = "amber"
    _instrumentation: Instrumentation

    def __init__(
        self,
        *,
        api_key: str | None = None,
        instrumentation: Instrumentation | None = None,
        dependencies: Dependencies | None = None,
    ) -> None:
        resolved_key = api_key or os.environ.get(_AMBER_API_KEY_ENV)
        if not resolved_key:
            raise ConfigurationError(
                message=(
                    "AmberSandboxClient requires an Amber API key: pass `api_key` or set "
                    f"`{_AMBER_API_KEY_ENV}`"
                ),
                error_code=ErrorCode.SANDBOX_CONFIG_INVALID,
                op="start",
                context={"backend": self.backend_id},
            )
        amber_sdk = _import_amber_sdk()
        # An explicit key skips the SDK's other key sources, and `browser_login=False` keeps a
        # library from ever starting the SDK's interactive sign-in.
        self._amber = amber_sdk.AsyncAmberClient(api_key=resolved_key, browser_login=False)
        self._instrumentation = (
            instrumentation if instrumentation is not None else Instrumentation()
        )
        self._dependencies = dependencies

    @redact_mount_error_data
    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: AmberSandboxClientOptions,
    ) -> SandboxSession:
        manifest = _resolve_manifest_root(manifest)
        self._validate_manifest_for_create(manifest)
        _reject_unsupported_manifest(manifest)
        session_id = uuid.uuid4()
        snapshot_instance = resolve_snapshot(snapshot, str(session_id))

        box = await self._amber.create(
            **_create_kwargs(
                size=options.size,
                network=options.network,
                allow_hosts=options.allow_hosts,
                template=options.template,
                ttl_seconds=options.ttl_seconds,
            )
        )
        try:
            state = AmberSandboxSessionState(
                session_id=session_id,
                manifest=manifest,
                snapshot=snapshot_instance,
                box_id=box.id,
                size=options.size,
                network=options.network,
                allow_hosts=options.allow_hosts,
                template=options.template,
                ttl_seconds=options.ttl_seconds,
            )
            inner = AmberSandboxSession.from_state(state, sandbox=box)
            return self._wrap_session(inner, instrumentation=self._instrumentation)
        except Exception:
            # Nothing owns the new box yet, so delete it rather than leave it running.
            try:
                await box.delete()
            except Exception:
                pass
            raise

    async def close(self) -> None:
        """Close the underlying `AsyncAmberClient` connection pool."""
        await self._amber.aclose()

    async def __aenter__(self) -> AmberSandboxClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def delete(self, session: SandboxSession) -> SandboxSession:
        inner = session._inner
        if not isinstance(inner, AmberSandboxSession):
            raise TypeError("AmberSandboxClient.delete expects an AmberSandboxSession")
        await inner.shutdown()
        return session

    @redact_mount_error_data
    async def resume(
        self,
        state: SandboxSessionState,
    ) -> SandboxSession:
        if not isinstance(state, AmberSandboxSessionState):
            raise TypeError("AmberSandboxClient.resume expects an AmberSandboxSessionState")
        state.assert_path_grants_rebound()
        _reject_unsupported_manifest(state.manifest)

        box: Any = None
        not_found_types = _amber_exception_types("AmberNotFoundError")
        try:
            box = await self._amber.get(state.box_id)
        except Exception as e:
            # Recreate only when Amber confirms the box is gone. Any other failure propagates, so
            # a transient error cannot leave the original box running beside a replacement.
            if not (not_found_types and isinstance(e, not_found_types)):
                raise
        if box is not None and _box_is_live(box):
            inner = AmberSandboxSession.from_state(state, sandbox=box)
            inner._set_start_state_preserved(True, system=True)
            return self._wrap_session(inner, instrumentation=self._instrumentation)

        replacement = await self._amber.create(
            **_create_kwargs(
                size=state.size,
                network=state.network,
                allow_hosts=state.allow_hosts,
                template=state.template,
                ttl_seconds=state.ttl_seconds,
            )
        )
        previous = (state.box_id, state.workspace_root_ready)
        try:
            state.box_id = replacement.id
            state.workspace_root_ready = False
            inner = AmberSandboxSession.from_state(state, sandbox=replacement)
            inner._set_start_state_preserved(False, system=False)
            return self._wrap_session(inner, instrumentation=self._instrumentation)
        except Exception:
            # Nothing owns the replacement box yet, so delete it and leave the caller's state as
            # it was.
            state.box_id, state.workspace_root_ready = previous
            try:
                await replacement.delete()
            except Exception:
                pass
            raise

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return self._deserialize_session_state_payload(payload, AmberSandboxSessionState)


__all__ = [
    "AmberSandboxClient",
    "AmberSandboxClientOptions",
    "AmberSandboxSession",
    "AmberSandboxSessionState",
]

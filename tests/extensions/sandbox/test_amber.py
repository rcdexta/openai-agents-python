"""Tests for the Amber sandbox backend.

The `amber-sandbox` package is not a dependency of this repository, so these tests install an
in-memory `amber_sandbox` module. The double is needed at the provider-wire boundary that
`agents.testing.scripted_sandbox_session()` cannot preserve: the Amber client and box calls, their
argument shapes, Amber's result model, and Amber's error types. No test creates a live box or
opens a network connection.
"""

from __future__ import annotations

import functools
import importlib
import io
import json
import logging
import posixpath
import sys
import tarfile
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agents import Runner
from agents.extensions.sandbox import (
    AmberSandboxClient,
    AmberSandboxClientOptions,
    AmberSandboxSessionState,
)
from agents.run import RunConfig
from agents.sandbox import Group, Manifest, SandboxAgent, SandboxRunConfig, User
from agents.sandbox.entries import (
    File,
    InContainerMountStrategy,
    RcloneMountPattern,
    S3Mount,
)
from agents.sandbox.errors import (
    ConfigurationError,
    ExecTimeoutError,
    ExecTransportError,
    ExposedPortUnavailableError,
    MountConfigError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
)
from agents.sandbox.manifest import Environment
from agents.sandbox.session.sandbox_session_state import SandboxSessionState
from agents.sandbox.snapshot import LocalSnapshotSpec
from agents.testing import ScriptedModel
from tests._fake_workspace_paths import resolve_fake_workspace_path
from tests.test_responses import (
    get_final_output_message,
    get_function_tool,
    get_function_tool_call,
)

_TEST_KEY = "test-amber-api-key"
_PRIVATE_DETAIL = "synthetic-private-detail"
_ROOT = "/home/agent/workspace"
# Amber runs commands as the unprivileged `agent` user, which can create directories only in its
# home and in the shared temporary directories.
_AGENT_WRITABLE = ("/home/agent", "/tmp", "/var/tmp")
# Amber accepts only these per-command users and rejects others before sending the request.
_AMBER_USERS = (None, "agent", "owner")


class _FakeAmberError(Exception):
    pass


class _FakeAmberConfigError(_FakeAmberError):
    pass


class _FakeAmberTimeoutError(_FakeAmberError):
    pass


class _FakeAmberApiError(_FakeAmberError):
    def __init__(self, *, status: int, code: str, retryable: bool = False) -> None:
        self.status = status
        self.code = code
        self.message = _PRIVATE_DETAIL
        self.retryable = retryable
        super().__init__(f"[{status} {code}] {_PRIVATE_DETAIL}")


class _FakeAmberNotFoundError(_FakeAmberApiError):
    def __init__(self) -> None:
        super().__init__(status=404, code="not_found")


@dataclass(frozen=True)
class _FakeExecResult:
    """Mirror of `amber_sdk.models.ExecResult`, including its documented `returncode` rule."""

    exit_code: int | None
    stdout: bytes = b""
    stderr: bytes = b""
    signal: int | None = None
    timed_out: bool = False

    @property
    def returncode(self) -> int:
        if self.timed_out:
            return 124
        if self.exit_code is not None:
            return self.exit_code
        if self.signal is not None:
            return 128 + self.signal
        return 125


ExecHandler = Callable[[list[str], dict[str, Any]], "_FakeExecResult | None"]


class _FakeBox:
    def __init__(self, fake: _FakeAmber, box_id: str) -> None:
        self._fake = fake
        self.id = box_id
        self.info = SimpleNamespace(id=box_id, state="running")
        self.exec_calls: list[tuple[list[str], dict[str, Any]]] = []
        self.uploads: list[tuple[str, bytes, str | None]] = []
        self.handlers: list[ExecHandler] = []
        self.exec_error: BaseException | None = None
        self.dirs: set[str] = {"/", "/home", "/home/agent", "/tmp", "/var", "/var/tmp"}

    def _mkdir(self, path: str) -> _FakeExecResult:
        if not any(path == top or path.startswith(top + "/") for top in _AGENT_WRITABLE):
            if path in self.dirs:
                return _FakeExecResult(exit_code=0)
            return _FakeExecResult(exit_code=1, stderr=b"mkdir: Permission denied")
        while path not in self.dirs:
            self.dirs.add(path)
            path = posixpath.dirname(path)
        return _FakeExecResult(exit_code=0)

    async def exec(
        self,
        cmd: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        stdin: bytes | None = None,
        timeout: float | None = None,
    ) -> _FakeExecResult:
        argv = list(cmd)
        kwargs: dict[str, Any] = {
            "cwd": cwd,
            "env": env,
            "user": user,
            "stdin": stdin,
            "timeout": timeout,
        }
        self.exec_calls.append((argv, kwargs))
        if user not in _AMBER_USERS:
            raise _FakeAmberConfigError('user must be "agent" or "owner"')
        if self.exec_error is not None:
            raise self.exec_error
        resolved = resolve_fake_workspace_path(argv, symlinks={}, home_dir="/home/agent")
        if resolved is not None:
            return _FakeExecResult(
                exit_code=resolved.exit_code,
                stdout=resolved.stdout.encode(),
                stderr=resolved.stderr.encode(),
            )
        for handler in self.handlers:
            result = handler(argv, kwargs)
            if result is not None:
                return result
        if argv[:2] == ["mkdir", "-p"]:
            return self._mkdir(argv[-1])
        return _FakeExecResult(exit_code=0)

    async def upload_bytes(
        self, remote_path: str, data: bytes, *, mode: int | None = None, user: str | None = None
    ) -> None:
        # Amber's copy-in opens the target without creating missing parents.
        if posixpath.dirname(remote_path) not in self.dirs:
            raise _FakeAmberApiError(status=422, code="copy_failed")
        self.uploads.append((remote_path, bytes(data), user))

    async def refresh(self) -> SimpleNamespace:
        if self._fake.refresh_errors:
            raise self._fake.refresh_errors.pop(0)
        if self.info.state == "deleted":
            raise _FakeAmberNotFoundError()
        return self.info

    async def delete(self) -> dict[str, str]:
        return await _FakeAsyncAmberClient(self._fake).delete(self.id)


class _FakeAmber:
    """In-memory account state behind the fake `amber_sandbox` module."""

    def __init__(self) -> None:
        self.client_kwargs: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []
        self.delete_calls: list[str] = []
        self.boxes: dict[str, _FakeBox] = {}
        # Exec handlers that every new box starts with.
        self.box_handlers: list[ExecHandler] = []
        self.get_error: BaseException | None = None
        # Errors that the next box status lookups raise, in order.
        self.refresh_errors: list[BaseException] = []
        self.delete_error: BaseException | None = None
        self.closed = False

    def box(self, index: int = -1) -> _FakeBox:
        return list(self.boxes.values())[index]


class _FakeAsyncAmberClient:
    def __init__(self, fake: _FakeAmber, **kwargs: Any) -> None:
        self._fake = fake
        if kwargs:
            fake.client_kwargs.append(kwargs)

    async def create(self, **kwargs: Any) -> _FakeBox:
        self._fake.create_calls.append(kwargs)
        box = _FakeBox(self._fake, f"box-{len(self._fake.boxes) + 1}")
        box.handlers.extend(self._fake.box_handlers)
        self._fake.boxes[box.id] = box
        return box

    async def get(self, box_id: str) -> _FakeBox:
        self._fake.get_calls.append(box_id)
        if self._fake.get_error is not None:
            raise self._fake.get_error
        box = self._fake.boxes.get(box_id)
        if box is None or box.info.state == "deleted":
            raise _FakeAmberNotFoundError()
        return box

    async def delete(self, box_id: str) -> dict[str, str]:
        self._fake.delete_calls.append(box_id)
        if self._fake.delete_error is not None:
            raise self._fake.delete_error
        box = self._fake.boxes.get(box_id)
        if box is None or box.info.state == "deleted":
            raise _FakeAmberNotFoundError()
        box.info.state = "deleted"
        return {"id": box_id, "state": "deleted"}

    async def aclose(self) -> None:
        self._fake.closed = True


@pytest.fixture
def fake_amber(monkeypatch: pytest.MonkeyPatch) -> _FakeAmber:
    fake = _FakeAmber()
    module: Any = types.ModuleType("amber_sandbox")
    module.AsyncAmberClient = functools.partial(_FakeAsyncAmberClient, fake)
    module.AmberError = _FakeAmberError
    module.AmberConfigError = _FakeAmberConfigError
    module.AmberTimeoutError = _FakeAmberTimeoutError
    module.AmberApiError = _FakeAmberApiError
    module.AmberNotFoundError = _FakeAmberNotFoundError
    monkeypatch.setitem(sys.modules, "amber_sandbox", module)
    monkeypatch.delenv("AMBER_API_KEY", raising=False)
    return fake


def _client() -> AmberSandboxClient:
    return AmberSandboxClient(api_key=_TEST_KEY)


def _tar_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_amber_module_imports_without_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    # Re-importing registers a new state class; restore the original registration on teardown.
    monkeypatch.setitem(
        SandboxSessionState._subclass_registry,
        "amber",
        SandboxSessionState._subclass_registry["amber"],
    )
    package = importlib.import_module("agents.extensions.sandbox")
    monkeypatch.setattr(package, "amber", sys.modules["agents.extensions.sandbox.amber"])
    monkeypatch.setitem(sys.modules, "amber_sandbox", None)
    for name in ("agents.extensions.sandbox.amber", "agents.extensions.sandbox.amber.sandbox"):
        monkeypatch.delitem(sys.modules, name)

    module = importlib.import_module("agents.extensions.sandbox.amber")

    with pytest.raises(ImportError, match="amber-sandbox"):
        module.AmberSandboxClient(api_key=_TEST_KEY)
    assert {
        "AmberSandboxClient",
        "AmberSandboxClientOptions",
        "AmberSandboxSession",
        "AmberSandboxSessionState",
    } <= set(package.__all__)


@pytest.mark.parametrize("api_key", [None, ""], ids=["unset", "empty"])
def test_client_without_a_key_fails_before_constructing_the_sdk_client(
    fake_amber: _FakeAmber, api_key: str | None
) -> None:
    with pytest.raises(ConfigurationError, match="AMBER_API_KEY"):
        AmberSandboxClient(api_key=api_key)

    assert fake_amber.client_kwargs == []


def test_client_key_comes_from_argument_or_environment_without_browser_login(
    fake_amber: _FakeAmber, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMBER_API_KEY", "test-env-key")

    AmberSandboxClient()
    AmberSandboxClient(api_key=_TEST_KEY)

    assert fake_amber.client_kwargs == [
        {"api_key": "test-env-key", "browser_login": False},
        {"api_key": _TEST_KEY, "browser_login": False},
    ]


@pytest.mark.asyncio
async def test_client_close_releases_the_sdk_client(fake_amber: _FakeAmber) -> None:
    async with _client():
        assert fake_amber.closed is False

    assert fake_amber.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected_create_kwargs"),
    [
        (AmberSandboxClientOptions(), {}),
        (AmberSandboxClientOptions(network="none"), {"network": "none"}),
        (
            AmberSandboxClientOptions(
                size="s",
                network="trusted",
                allow_hosts=("api.example.test",),
                template="base",
                ttl_seconds=600,
            ),
            {
                "size": "s",
                "network": "trusted",
                "allow_hosts": ["api.example.test"],
                "template": "base",
                "ttl_seconds": 600,
            },
        ),
    ],
    ids=["sdk-defaults", "explicit-none-network", "explicit"],
)
async def test_create_passes_only_configured_options(
    fake_amber: _FakeAmber,
    options: AmberSandboxClientOptions,
    expected_create_kwargs: dict[str, object],
) -> None:
    session = await _client().create(options=options)

    assert fake_amber.create_calls == [expected_create_kwargs]
    assert isinstance(session.state, AmberSandboxSessionState)
    assert session.state.box_id == "box-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("manifest", "expected_root"),
    [
        (None, _ROOT),
        (Manifest(), _ROOT),
        (Manifest(root="/var/tmp/project"), "/var/tmp/project"),
    ],
    ids=["no-manifest", "core-default-root", "explicit-root"],
)
async def test_core_default_root_moves_under_the_agent_home(
    fake_amber: _FakeAmber, manifest: Manifest | None, expected_root: str
) -> None:
    session = await _client().create(options=AmberSandboxClientOptions(), manifest=manifest)

    await session.start()

    assert session.state.manifest.root == expected_root
    assert fake_amber.box().exec_calls[0][0] == ["mkdir", "-p", "--", expected_root]


@pytest.mark.asyncio
async def test_session_state_round_trips_without_credentials(fake_amber: _FakeAmber) -> None:
    client = _client()
    options = AmberSandboxClientOptions.model_validate(
        AmberSandboxClientOptions(
            size="m", network="trusted", allow_hosts=("api.example.test",), ttl_seconds=900
        ).model_dump(mode="json")
    )
    session = await client.create(options=options)

    payload = client.serialize_session_state(session.state)
    restored = client.deserialize_session_state(json.loads(json.dumps(payload)))

    assert _TEST_KEY not in json.dumps(payload)
    assert payload["type"] == "amber"
    assert isinstance(restored, AmberSandboxSessionState)
    assert (
        restored.box_id,
        restored.size,
        restored.network,
        restored.allow_hosts,
        restored.template,
        restored.ttl_seconds,
    ) == ("box-1", "m", "trusted", ("api.example.test",), None, 900)


@pytest.mark.asyncio
async def test_start_prepares_the_root_then_runs_in_it_with_manifest_env(
    fake_amber: _FakeAmber,
) -> None:
    manifest = Manifest(
        entries={"notes.txt": File(content=b"hello"), "src/app.py": File(content=b"print()")},
        environment=Environment(value={"GREETING": "hi"}),
    )
    session = await _client().create(options=AmberSandboxClientOptions(), manifest=manifest)
    box = fake_amber.box()

    await session.start()
    result = await session.exec("printenv", "GREETING", shell=False)

    assert box.exec_calls[0] == (
        ["mkdir", "-p", "--", _ROOT],
        {"cwd": "/", "env": {"GREETING": "hi"}, "user": None, "stdin": None, "timeout": 30.0},
    )
    assert {kwargs["cwd"] for argv, kwargs in box.exec_calls if argv[0] != "mkdir"} == {_ROOT}
    assert all(kwargs["env"] == {"GREETING": "hi"} for _argv, kwargs in box.exec_calls)
    assert sorted(box.uploads) == [
        (f"{_ROOT}/notes.txt", b"hello", None),
        (f"{_ROOT}/src/app.py", b"print()", None),
    ]
    assert result.ok()


@pytest.mark.asyncio
async def test_exec_maps_amber_results_and_users(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    box = fake_amber.box()
    box.handlers.append(
        lambda argv, _kwargs: (
            _FakeExecResult(exit_code=None, stdout=b"partial", signal=9)
            if argv == ["sleep", "60"]
            else None
        )
    )

    killed = await session.exec("sleep", "60", shell=False)
    await session.exec("id", "-un", shell=False, user="owner")

    assert (killed.exit_code, killed.stdout) == (137, b"partial")
    assert box.exec_calls[-1] == (
        ["id", "-un"],
        {"cwd": None, "env": None, "user": "owner", "stdin": None, "timeout": None},
    )


@pytest.mark.asyncio
async def test_exec_as_a_user_amber_does_not_have_fails_without_retry(
    fake_amber: _FakeAmber,
) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())

    with pytest.raises(ExecTransportError) as caught:
        await session.exec("id", shell=False, user="alice")

    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_exec_reports_timeouts_as_exec_timeout_errors(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    box = fake_amber.box()
    box.handlers.append(lambda _argv, _kwargs: _FakeExecResult(exit_code=None, timed_out=True))

    with pytest.raises(ExecTimeoutError):
        await session.exec("sleep", "5", shell=False, timeout=0)
    assert box.exec_calls[-1][1]["timeout"] == 0.001

    box.exec_error = _FakeAmberTimeoutError("client deadline")
    with pytest.raises(ExecTimeoutError):
        await session.exec("sleep", "5", shell=False, timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [True, False])
async def test_exec_transport_errors_keep_retryability_without_provider_text(
    fake_amber: _FakeAmber, retryable: bool
) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    fake_amber.box().exec_error = _FakeAmberApiError(
        status=503, code="service_unreachable", retryable=retryable
    )

    with pytest.raises(ExecTransportError) as caught:
        await session.exec("true", shell=False)

    error = caught.value
    assert error.retryable is retryable
    assert error.context["provider_error_code"] == "service_unreachable"
    assert error.context["http_status"] == 503
    assert _PRIVATE_DETAIL not in str(error)
    assert _PRIVATE_DETAIL not in repr(error.context)


@pytest.mark.asyncio
async def test_read_returns_file_bytes_and_maps_missing_files(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    await session.start()
    box = fake_amber.box()

    def respond(argv: list[str], _kwargs: dict[str, Any]) -> _FakeExecResult | None:
        if argv == ["cat", "--", f"{_ROOT}/data.bin"]:
            return _FakeExecResult(exit_code=0, stdout=b"\x00\xffdata")
        if argv == ["cat", "--", f"{_ROOT}/missing.txt"]:
            return _FakeExecResult(exit_code=1, stderr=b"No such file or directory")
        if argv[:2] == ["sh", "-c"] and "READ_PATH_PROBE" in argv[2]:
            return _FakeExecResult(exit_code=1)
        return None

    box.handlers.append(respond)

    assert (await session.read(Path("data.bin"))).read() == b"\x00\xffdata"
    with pytest.raises(WorkspaceReadNotFoundError):
        await session.read(Path("missing.txt"))


@pytest.mark.asyncio
async def test_bounded_read_reads_only_a_prefix(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    await session.start()
    box = fake_amber.box()

    def respond(argv: list[str], _kwargs: dict[str, Any]) -> _FakeExecResult | None:
        if argv[:2] == ["/bin/sh", "-c"] and "head -c" in argv[2]:
            if argv[4] == f"{_ROOT}/missing.txt":
                return _FakeExecResult(exit_code=44)
            return _FakeExecResult(exit_code=0, stdout=b"abc"[: int(argv[5])])
        return None

    box.handlers.append(respond)

    assert await session.read_bounded(Path("log.txt"), max_bytes=2) == b"ab"
    with pytest.raises(WorkspaceReadNotFoundError):
        await session.read_bounded(Path("missing.txt"), max_bytes=2)


@pytest.mark.asyncio
async def test_workspace_survives_box_replacement_through_the_snapshot(
    fake_amber: _FakeAmber, tmp_path: Path
) -> None:
    archive = _tar_bytes({"./notes.txt": b"saved"})
    client = _client()
    manifest = Manifest(entries={"notes.txt": File(content=b"saved")})
    session = await client.create(
        options=AmberSandboxClientOptions(ttl_seconds=600),
        manifest=manifest,
        snapshot=LocalSnapshotSpec(base_path=tmp_path),
    )
    first_box = fake_amber.box()

    def respond_with_archive(argv: list[str], _kwargs: dict[str, Any]) -> _FakeExecResult | None:
        if argv[:2] == ["sh", "-c"] and argv[2].endswith(f"-C {_ROOT} -cf - ."):
            return _FakeExecResult(exit_code=0, stdout=archive)
        return None

    first_box.handlers.append(respond_with_archive)
    await session.start()
    await session.aclose()
    payload = client.serialize_session_state(session.state)

    resumed = await client.resume(client.deserialize_session_state(payload))
    await resumed.start()
    second_box = fake_amber.box()

    assert fake_amber.delete_calls == ["box-1"]
    assert fake_amber.create_calls == [{"ttl_seconds": 600}] * 2
    assert resumed.state.box_id == second_box.id == "box-2"
    hydrate = [
        (argv, kwargs) for argv, kwargs in second_box.exec_calls if kwargs["stdin"] is not None
    ]
    assert hydrate == [
        (
            ["sh", "-c", f"mkdir -p -- {_ROOT} && tar -C {_ROOT} -xf -"],
            {"cwd": "/", "env": None, "user": None, "stdin": archive, "timeout": 300.0},
        )
    ]


@pytest.mark.asyncio
async def test_hydrate_rejects_an_unsafe_archive_before_it_reaches_the_box(
    fake_amber: _FakeAmber,
) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())

    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(_tar_bytes({"../escape.txt": b"x"})))

    assert fake_amber.box().exec_calls == []


@pytest.mark.asyncio
async def test_resume_reattaches_to_a_live_box(fake_amber: _FakeAmber) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    await session.start()
    state = client.deserialize_session_state(client.serialize_session_state(session.state))

    resumed = await client.resume(state)

    assert fake_amber.get_calls == ["box-1"]
    assert len(fake_amber.create_calls) == 1
    assert resumed.state.box_id == "box-1"
    assert await resumed.running() is True


@pytest.mark.asyncio
async def test_resume_replaces_a_box_that_is_going_away(fake_amber: _FakeAmber) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    fake_amber.box().info.state = "deleting"

    resumed = await client.resume(session.state)

    assert resumed.state.box_id == "box-2"
    assert resumed.state.workspace_root_ready is False


@pytest.mark.asyncio
async def test_resume_does_not_replace_a_box_after_a_transient_error(
    fake_amber: _FakeAmber,
) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    fake_amber.get_error = _FakeAmberApiError(
        status=503, code="service_unreachable", retryable=True
    )

    with pytest.raises(_FakeAmberApiError):
        await client.resume(session.state)

    assert len(fake_amber.create_calls) == 1


@pytest.mark.asyncio
async def test_runner_keeps_the_live_workspace_after_a_transient_status_error(
    fake_amber: _FakeAmber, tmp_path: Path
) -> None:
    # The runner checks `running()` before every later turn and restarts a session that is not
    # running, which would apply the manifest again over the agent's work.
    fake_amber.refresh_errors.append(
        _FakeAmberApiError(status=503, code="service_unreachable", retryable=True)
    )
    agent = SandboxAgent(
        name="sandbox",
        model=ScriptedModel(
            steps=[
                [get_function_tool_call("noop", "{}")],
                [get_final_output_message("done")],
            ]
        ),
        tools=[get_function_tool("noop", "ok")],
        default_manifest=Manifest(entries={"README.md": File(content=b"read me")}),
    )
    run_config = RunConfig(
        sandbox=SandboxRunConfig(
            client=_client(),
            options=AmberSandboxClientOptions(),
            snapshot=LocalSnapshotSpec(base_path=tmp_path),
        ),
    )

    result = await Runner.run(agent, "hello", run_config=run_config)

    assert result.final_output == "done"
    assert fake_amber.refresh_errors == []
    assert fake_amber.box().uploads == [(f"{_ROOT}/README.md", b"read me", None)]


@pytest.mark.asyncio
async def test_running_is_false_once_the_box_is_gone(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())
    await session.start()
    fake_amber.boxes["box-1"].info.state = "deleted"

    assert await session.running() is False


@pytest.mark.asyncio
async def test_resume_deletes_the_replacement_box_when_session_setup_fails(
    fake_amber: _FakeAmber, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    await session.start()
    await session.aclose()
    state = client.deserialize_session_state(client.serialize_session_state(session.state))

    def fail_to_wrap(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("session setup failed")

    monkeypatch.setattr(client, "_wrap_session", fail_to_wrap)

    with pytest.raises(RuntimeError, match="session setup failed"):
        await client.resume(state)

    assert fake_amber.delete_calls == ["box-1", "box-2"]
    assert fake_amber.boxes["box-2"].info.state == "deleted"
    assert (state.box_id, state.workspace_root_ready) == ("box-1", True)


@pytest.mark.asyncio
async def test_cleanup_deletes_the_box_exactly_once(fake_amber: _FakeAmber) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    await session.start()

    await session.aclose()
    await client.delete(session)

    assert fake_amber.delete_calls == ["box-1"]
    assert await session.running() is False


@pytest.mark.asyncio
async def test_failed_delete_is_logged_and_retried_by_client_delete(
    fake_amber: _FakeAmber, caplog: pytest.LogCaptureFixture
) -> None:
    client = _client()
    session = await client.create(options=AmberSandboxClientOptions())
    fake_amber.delete_error = _FakeAmberApiError(
        status=503, code="service_unreachable", retryable=True
    )

    with caplog.at_level(logging.WARNING, logger="agents.extensions.sandbox.amber.sandbox"):
        await session.shutdown()
    fake_amber.delete_error = None
    await client.delete(session)

    assert fake_amber.delete_calls == ["box-1", "box-1"]
    assert fake_amber.box().info.state == "deleted"
    assert "Failed to delete Amber sandbox" in caplog.text
    assert _PRIVATE_DETAIL not in caplog.text


@pytest.mark.asyncio
async def test_mount_entries_are_rejected_before_a_box_is_created(
    fake_amber: _FakeAmber,
) -> None:
    manifest = Manifest(
        entries={
            "bucket": S3Mount(
                bucket="bucket",
                mount_strategy=InContainerMountStrategy(pattern=RcloneMountPattern()),
            )
        }
    )

    with pytest.raises(MountConfigError):
        await _client().create(options=AmberSandboxClientOptions(), manifest=manifest)

    assert fake_amber.create_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "manifest",
    [
        Manifest(users=[User(name="alice")]),
        Manifest(groups=[Group(name="builders", users=[User(name="alice")])]),
    ],
    ids=["users", "groups"],
)
async def test_manifest_accounts_are_rejected_before_a_box_is_created(
    fake_amber: _FakeAmber, manifest: Manifest
) -> None:
    with pytest.raises(ConfigurationError, match="users or groups"):
        await _client().create(options=AmberSandboxClientOptions(), manifest=manifest)

    assert fake_amber.create_calls == []


@pytest.mark.asyncio
async def test_pty_and_exposed_ports_are_unsupported(fake_amber: _FakeAmber) -> None:
    session = await _client().create(options=AmberSandboxClientOptions())

    assert session.supports_pty() is False
    with pytest.raises(NotImplementedError):
        await session.pty_exec_start("bash", shell=False)
    with pytest.raises(ExposedPortUnavailableError):
        await session.resolve_exposed_port(8080)


@pytest.mark.asyncio
async def test_runner_creates_uses_and_deletes_an_amber_box(
    fake_amber: _FakeAmber, tmp_path: Path
) -> None:
    archive = _tar_bytes({"./README.md": b"read me"})

    def respond_with_archive(argv: list[str], _kwargs: dict[str, Any]) -> _FakeExecResult | None:
        if argv[:2] == ["sh", "-c"] and argv[2].endswith(f"-C {_ROOT} -cf - ."):
            return _FakeExecResult(exit_code=0, stdout=archive)
        return None

    fake_amber.box_handlers.append(respond_with_archive)
    agent = SandboxAgent(
        name="sandbox",
        model=ScriptedModel(steps=[[get_final_output_message("done")]]),
        default_manifest=Manifest(entries={"README.md": File(content=b"read me")}),
    )
    run_config = RunConfig(
        sandbox=SandboxRunConfig(
            client=_client(),
            options={"size": "s"},
            snapshot=LocalSnapshotSpec(base_path=tmp_path),
        ),
    )

    result = await Runner.run(agent, "hello", run_config=run_config)

    box = fake_amber.box()
    assert result.final_output == "done"
    assert fake_amber.create_calls == [{"size": "s"}]
    assert box.uploads == [(f"{_ROOT}/README.md", b"read me", None)]
    assert fake_amber.delete_calls == [box.id]
    assert [path.read_bytes() for path in tmp_path.glob("*.tar")] == [archive]
    sandbox_state = result.to_state()._sandbox
    assert sandbox_state is not None
    assert sandbox_state["session_state"]["box_id"] == box.id
    assert _TEST_KEY not in json.dumps(sandbox_state)

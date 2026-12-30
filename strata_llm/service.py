"""Start Strata on demand, and stop the instances this plugin started itself.

When the selected configuration points at a local address and nothing answers there, the run node
asks this module to launch the service the official way:

* a run configuration from ``strata launch`` (or a saved profile) is started with
  ``<terminal python> strata.py serve --profile <profile-id | config path> --host 127.0.0.1 --port <port>``;
* an install configuration is started the same way (``strata serve`` accepts a config path too); if
  a terminal has no ``strata.py``, ``serve/server.py --engine strata --config ...`` is used instead.

The process is spawned directly (no ``cmd`` / ``.bat``, no browser window), its output goes to a
log file under the system temp folder, and the node waits until ``/v1/status`` answers.  Instances
started here are *owned* by this plugin: they are tracked by URL and are stopped (process tree)
when the node unloads after inference, or when ComfyUI exits.  A Strata that was already running
before the plugin looked (started by the user or the Strata app) is never killed by the plugin.

Advanced / testing: set ``STRATA_START_COMMAND`` to a JSON array (e.g.
``["python.exe","strata.py","serve","--profile","{profile}","--port","{port}"]``) to override the
command line; placeholders ``{profile} {config} {port} {host} {python} {terminal}`` are replaced.
"""
from __future__ import annotations

import atexit
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .client import PROBE_TIMEOUT_S, StrataClient, StrataConnectionError, StrataError, normalize_root

_LOG_DIR_NAME = "comfyui-strata-llm"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_DEFAULT_START_TIMEOUT_S = 900.0


def _start_timeout_s() -> float:
    raw = os.environ.get("STRATA_START_TIMEOUT_S", "").strip()
    try:
        value = float(raw)
    except ValueError:
        return _DEFAULT_START_TIMEOUT_S
    return value if value > 0 else _DEFAULT_START_TIMEOUT_S


def auto_start_enabled() -> bool:
    raw = os.environ.get("STRATA_AUTO_START", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "disabled")


@dataclass
class LaunchCommand:
    argv: list[str]
    cwd: str | None
    log_path: str
    describe: str


@dataclass
class OwnedServer:
    root: str
    proc: subprocess.Popen
    log_path: str
    argv: list[str]
    started_at: float


_LOCK = threading.RLock()
_OWNED: dict[str, OwnedServer] = {}


# --------------------------------------------------------------------------- helpers
def _emit(log: Callable[[str], None] | None, message: str) -> None:
    if log is not None:
        log(message)


def _log_dir() -> Path:
    directory = Path(tempfile.gettempdir()) / _LOG_DIR_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _root_parts(root: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(root)
    host = parts.hostname or ""
    try:
        port = parts.port
    except ValueError:
        port = None
    if not port:
        port = 443 if parts.scheme == "https" else 80
    return parts.scheme, host, int(port)


def is_loopback_url(root: str) -> bool:
    try:
        return _root_parts(normalize_root(root))[1].lower() in _LOOPBACK_HOSTS
    except StrataError:
        return False


def _find_terminal(config_path: str) -> Path | None:
    """The Strata terminal folder recorded as ``cwd`` in a run configuration (or its terminal/current)."""
    try:
        with open(config_path, "r", encoding="utf-8-sig") as stream:
            cfg = json.load(stream)
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    cwd = cfg.get("cwd")
    if not isinstance(cwd, str) or not cwd.strip():
        return None
    base = Path(cwd)
    for candidate in (base, base.parent / "current"):
        try:
            if (candidate / "strata.py").is_file() or (candidate / "serve" / "server.py").is_file():
                return candidate
        except OSError:
            continue
    return None


def _terminal_python(terminal: Path) -> Path | None:
    for rel in (("python", "python.exe"), ("python", "bin", "python3"), ("python", "bin", "python")):
        candidate = terminal.joinpath(*rel)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _custom_command(cfg: dict, *, port: int, host: str, python: Path | None, terminal: Path | None) -> list[str] | None:
    """$STRATA_START_COMMAND (JSON array of strings) with the placeholders filled in; None when unset."""
    raw = os.environ.get("STRATA_START_COMMAND", "").strip()
    if not raw:
        return None
    try:
        items = json.loads(raw)
    except ValueError as exc:
        raise StrataError(f"环境变量 STRATA_START_COMMAND 不是合法的 JSON（{exc}）") from None
    if not isinstance(items, list) or not items or not all(isinstance(x, str) for x in items):
        raise StrataError("环境变量 STRATA_START_COMMAND 需为 JSON 字符串数组")
    values = {
        "{profile}": str(cfg.get("profile_id") or ""),
        "{config}": str(cfg.get("config_path") or ""),
        "{port}": str(port),
        "{host}": host,
        "{python}": str(python) if python else "",
        "{terminal}": str(terminal) if terminal else "",
    }
    argv: list[str] = []
    for item in items:
        for key, value in values.items():
            item = item.replace(key, value)
        argv.append(item)
    if not argv[0].strip():
        raise StrataError("环境变量 STRATA_START_COMMAND 的第一项（可执行文件）为空")
    return argv


def build_launch(cfg: dict) -> LaunchCommand:
    """The command that starts the Strata service described by a config-node payload."""
    root = normalize_root(str(cfg.get("base_url") or ""))
    _scheme, url_host, port = _root_parts(root)
    if not is_loopback_url(root):
        raise StrataError(
            f"目标地址 {root} 不是本机回环地址，无法自动启动；请先手动启动该服务，或把服务地址改为 127.0.0.1 上的配置。")
    bind_host = "127.0.0.1"
    config_path = str(cfg.get("config_path") or "").strip()
    terminal = _find_terminal(config_path) if config_path and Path(config_path).is_file() else None
    python = _terminal_python(terminal) if terminal is not None else None
    log_path = str(_log_dir() / f"strata-{url_host.replace(':', '_')}-{port}.log")

    custom = _custom_command(cfg, port=port, host=bind_host, python=python, terminal=terminal)
    if custom is not None:
        return LaunchCommand(argv=custom, cwd=str(terminal) if terminal is not None else None,
                             log_path=log_path, describe=" ".join(custom))

    if not config_path:
        raise StrataError(
            "当前选择为「自动检测（当前运行的服务）」，不知道该启动哪个 Strata 配置；"
            "请在「Strata 配置」节点选择一个具体配置（或先手动启动 Strata）。")
    if not Path(config_path).is_file():
        raise StrataError(f"所选配置的配置文件不存在：{config_path}")
    if terminal is None:
        raise StrataError(
            f"找不到 Strata 终端目录（配置文件 {config_path} 里的 cwd 无效），无法自动启动；请手动启动 Strata。")
    if python is None:
        raise StrataError(f"在 {terminal} 下找不到 Strata 自带的 Python（python/python.exe），无法自动启动；请手动启动 Strata。")

    profile_ref = str(cfg.get("profile_id") or "").strip() or config_path
    strata_py = terminal / "strata.py"
    server_py = terminal / "serve" / "server.py"
    if strata_py.is_file():
        argv = [str(python), str(strata_py), "serve", "--profile", profile_ref,
                "--host", bind_host, "--port", str(port)]
        describe = f"strata serve --profile {profile_ref} --port {port}"
    elif server_py.is_file():
        argv = [str(python), str(server_py), "--engine", "strata", "--config", config_path,
                "--host", bind_host, "--port", str(port)]
        describe = f"serve/server.py --config {Path(config_path).name} --port {port}"
    else:
        raise StrataError(f"在 {terminal} 下找不到 strata.py 或 serve/server.py，无法自动启动；请手动启动 Strata。")
    return LaunchCommand(argv=argv, cwd=str(terminal), log_path=log_path, describe=describe)


def _tail(log_path: str, max_lines: int = 12, max_chars: int = 1800) -> str:
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as stream:
            lines = [line.rstrip() for line in stream.read().splitlines() if line.strip()]
    except OSError:
        return ""
    text = "\n".join(lines[-max_lines:])
    return text[-max_chars:]


def _terminate(proc: subprocess.Popen) -> None:
    """End a process and its children (the engine is a child of the server)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=20,
            )
        except Exception:  # noqa: BLE001 - fall back to terminate() below
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _start_and_wait(launch: LaunchCommand, client: StrataClient,
                    log: Callable[[str], None] | None) -> dict:
    try:
        handle = open(launch.log_path, "wb")
    except OSError as exc:
        raise StrataError(f"无法创建 Strata 启动日志 {launch.log_path}：{exc}") from None

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUNBUFFERED", "1")
    kwargs: dict[str, Any] = {
        "cwd": launch.cwd, "env": env,
        "stdin": subprocess.DEVNULL, "stdout": handle, "stderr": subprocess.STDOUT,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(launch.argv, **kwargs)
    except Exception as exc:  # noqa: BLE001 - surfaced as a StrataError with the command line
        handle.close()
        raise StrataError(f"启动 Strata 失败：{exc}（命令：{launch.describe}）") from None
    finally:
        try:
            handle.close()
        except OSError:
            pass

    started_at = time.time()
    timeout = _start_timeout_s()
    deadline = started_at + timeout
    next_note = started_at + 20.0
    owned = OwnedServer(root=client.root, proc=proc, log_path=launch.log_path,
                        argv=list(launch.argv), started_at=started_at)

    while True:
        code = proc.poll()
        if code is not None:
            # The process ended: did another instance win the port race, or did ours fail?
            try:
                status = client.get_status(timeout=1.5)
            except StrataError:
                status = None
            if isinstance(status, dict):
                _emit(log, f"启动进程已退出，但 {client.root} 上已有 Strata 在提供服务，直接使用它")
                return status
            raise StrataError(
                f"Strata 启动失败（进程退出，退出码 {code}）。命令：{launch.describe}\n"
                f"日志：{launch.log_path}\n{_tail(launch.log_path)}")

        try:
            status = client.get_status(timeout=1.5)
        except StrataConnectionError:
            status = None
        except StrataError:
            _terminate(proc)
            raise
        if isinstance(status, dict):
            with _LOCK:
                _OWNED[client.root] = owned
            _emit(log, f"Strata 已就绪（{client.root}，用时 {time.time() - started_at:.1f}s，"
                       f"PID {proc.pid}，日志 {launch.log_path}）")
            return status

        now = time.time()
        if now >= deadline:
            _terminate(proc)
            raise StrataError(
                f"启动 Strata 超时（{timeout:.0f}s），已结束该启动进程。命令：{launch.describe}\n"
                f"日志：{launch.log_path}\n{_tail(launch.log_path)}")
        if now >= next_note:
            _emit(log, f"等待 Strata 就绪… 已等待 {now - started_at:.0f}s（PID {proc.pid}，日志 {launch.log_path}）")
            next_note = now + 20.0
        time.sleep(0.35)


# --------------------------------------------------------------------------- public API
def ensure_running(cfg: dict, client: StrataClient,
                   log: Callable[[str], None] | None = None) -> tuple[dict, bool]:
    """-> (status, auto_started).

    Probes ``/v1/status``; when nothing answers and auto-start is allowed (local address, specific
    config selected, ``STRATA_AUTO_START`` not disabled) the Strata service is started and awaited.
    HTTP errors from a running service (401, ...) propagate without trying to start anything.
    """
    with _LOCK:
        try:
            return client.get_status(timeout=PROBE_TIMEOUT_S), False
        except StrataConnectionError as probe_error:
            first_error = probe_error
        if not auto_start_enabled():
            raise StrataError(f"{first_error}（已通过环境变量 STRATA_AUTO_START 禁用自动启动）")
        try:
            launch = build_launch(cfg)
        except StrataError as exc:
            raise StrataError(f"{first_error}（未自动启动：{exc}）") from None
        _emit(log, f"未检测到 Strata 服务，正在按所选配置自动启动：{launch.describe}")
        status = _start_and_wait(launch, client, log)
        return status, True


def is_owned(root: str) -> bool:
    """Is the Strata at this URL a process this plugin started (and is it still registered)?"""
    try:
        key = normalize_root(root)
    except StrataError:
        return False
    with _LOCK:
        return key in _OWNED


def stop_owned(root: str) -> bool:
    """Stop the plugin-started Strata at this URL (process tree).  True if a live process was stopped."""
    try:
        key = normalize_root(root)
    except StrataError:
        return False
    with _LOCK:
        owned = _OWNED.pop(key, None)
    if owned is None:
        return False
    alive = owned.proc.poll() is None
    _terminate(owned.proc)
    return alive


def shutdown_all() -> None:
    """atexit hook: never leave a plugin-started Strata behind when ComfyUI exits."""
    with _LOCK:
        roots = list(_OWNED)
    for root in roots:
        try:
            stop_owned(root)
        except Exception:  # noqa: BLE001 - interpreter shutdown must not fail
            pass


atexit.register(shutdown_all)

"""Discover Strata run configurations ("Strata 配置") for the ComfyUI nodes.

Strata keeps its run configurations in a few well known places:

* ``%LOCALAPPDATA%\\Strata\\launch\\<name>.json`` - the configurations ``strata launch`` wrote
  (their ``<name>.choices.json`` files are screens/choice snapshots, not run configurations);
* ``<install>\\strata-<model>.json`` - the configurations ``setup`` wrote into an install folder.
  The install folders are listed in ``%APPDATA%\\Strata\\settings.json`` ("installs");
* ``%APPDATA%\\Strata\\profiles\\*.json`` - saved serving profiles.  A profile only points at a
  run configuration (``source_config``) and carries a few overrides such as ``host`` / ``port``.

A profile's overrides win over the values written in its run configuration.  Nothing here talks
to the network and nothing is ever written: discovery is a read-only scan and a missing or
malformed file is simply skipped.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

AUTO_KEY = "__auto__"
AUTO_LABEL = "自动检测（当前运行的服务）"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_URL = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"

_CONTEXT_FLAGS = ("--max-context", "--max-ctx", "--context")
_WILDCARD_HOSTS = {"0.0.0.0", "::", "[::]", ""}


def _windows() -> bool:
    return os.name == "nt"


def _home() -> Path:
    return Path.home()


def state_base() -> Path:
    """Strata's per-user state folder (same rule as strata_control.paths.state_base)."""
    env = os.environ
    if _windows():
        local = env.get("LOCALAPPDATA") or str(_home() / "AppData" / "Local")
        return Path(local) / "Strata"
    return Path(env.get("XDG_STATE_HOME") or str(_home() / ".local" / "state")) / "strata"


def launch_dir() -> Path:
    """Where ``strata launch`` writes its run configurations."""
    return state_base() / "launch"


def config_base() -> Path:
    env = os.environ
    if _windows():
        roaming = env.get("APPDATA") or str(_home() / "AppData" / "Roaming")
        return Path(roaming) / "Strata"
    return Path(env.get("XDG_CONFIG_HOME") or str(_home() / ".config")) / "strata"


def settings_path() -> Path:
    return config_base() / "settings.json"


def profile_dir() -> Path:
    explicit = os.environ.get("STRATA_PROFILE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    return config_base() / "profiles"


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _load_json(path: str | Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8-sig") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _arg_int(args: list, flag: str) -> int | None:
    for i, item in enumerate(args[:-1]):
        if str(item) == flag:
            return _as_int(args[i + 1])
    return None


def _json_files(directory: Path, pattern: str) -> list[Path]:
    try:
        if not directory.is_dir():
            return []
        return sorted(p for p in directory.glob(pattern) if p.is_file())
    except OSError:
        return []


def _install_dirs(settings_file: Path) -> list[Path]:
    """Install folders: settings.json's "installs", $STRATA_HOME\\install, $STRATA_INSTALL_DIR."""
    found: list[str] = []

    def add(p: Any) -> None:
        if not isinstance(p, (str, Path)):
            return
        text = str(p).strip()
        if not text:
            return
        key = _path_key(text)
        if key not in {_path_key(x) for x in found}:
            found.append(text)

    settings = _load_json(settings_file)
    if isinstance(settings, dict):
        installs = settings.get("installs")
        if isinstance(installs, list):
            for item in installs:
                add(item)
        elif isinstance(installs, str):
            add(installs)
    home = os.environ.get("STRATA_HOME", "").strip()
    if home:
        add(Path(home).expanduser() / "install")
    direct = os.environ.get("STRATA_INSTALL_DIR", "").strip()
    if direct:
        add(direct)
    return [Path(x).expanduser() for x in found if Path(x).expanduser().is_dir()]


def _read_run_config(path: Path) -> dict | None:
    """The interesting fields of one Strata run configuration, or None if the file is not one."""
    cfg = _load_json(path)
    if not isinstance(cfg, dict):
        return None
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    if not args and not any(k in cfg for k in ("model_name", "exe", "model")):
        return None

    model = cfg.get("model_name") or cfg.get("model")
    if not isinstance(model, str) or not model.strip():
        model = path.stem
    model = model.strip()

    context: int | None = None
    for flag in _CONTEXT_FLAGS:
        context = _arg_int(args, flag)
        if context and context > 0:
            break
        context = None
    if context is None:
        for key in ("max_context", "context"):
            value = _as_int(cfg.get(key))
            if value and value > 0:
                context = value
                break

    vision_block = cfg.get("vision")
    vision = ("--vision" in [str(a) for a in args]) or bool(vision_block)

    port = _as_int(cfg.get("port"))
    if not port or not (1 <= port <= 65535):
        port = DEFAULT_PORT

    api_key = cfg.get("api_key")
    if not isinstance(api_key, str):
        api_key = ""

    return {
        "model": model,
        "context": context,
        "vision": vision,
        "port": port,
        "api_key": api_key.strip(),
        "thinking": cfg.get("thinking") if isinstance(cfg.get("thinking"), str) else None,
        "effort": cfg.get("effort") if isinstance(cfg.get("effort"), str) else None,
    }


def _find_launcher(config_path: Path) -> str:
    """The run-<model>.bat next to an install config, when there is one (only used as a hint in errors)."""
    try:
        for bat in sorted(config_path.parent.glob("run-*.bat")):
            try:
                text = bat.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if config_path.name.lower() in text.lower():
                return str(bat)
    except OSError:
        pass
    return ""


@dataclass
class StrataProfile:
    """One selectable Strata configuration."""

    key: str
    source: str                  # "launch" | "install" | "profile"
    config_path: str
    model: str
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    context: int | None = None   # the run config's --max-context, when written in the file
    vision: bool = False
    api_key: str = ""
    launcher: str = ""
    profile_id: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def _add_file(found: list[tuple[str, Path, dict | None]], seen: set[str], kind: str, path: Path,
              profiles_by_source: dict[str, dict]) -> None:
    key = _path_key(path)
    if key in seen:
        return
    try:
        if not path.is_file():
            return
    except OSError:
        return
    seen.add(key)
    found.append((kind, path, profiles_by_source.get(key)))


def discover_profiles(*, launch_directory: str | Path | None = None,
                      install_directories: list[str | Path] | None = None,
                      profiles_directory: str | Path | None = None,
                      settings_file: str | Path | None = None) -> list[StrataProfile]:
    """Read-only scan of every Strata configuration this machine knows about.

    The optional keyword arguments override the default locations (tests, or a portable setup);
    ``None`` means "use the normal Strata locations".
    """
    ldir = Path(launch_directory) if launch_directory is not None else launch_dir()
    pdir = Path(profiles_directory) if profiles_directory is not None else profile_dir()
    sfile = Path(settings_file) if settings_file is not None else settings_path()
    idirs = ([Path(x) for x in install_directories] if install_directories is not None
             else _install_dirs(sfile))

    # saved profiles indexed by the run config they wrap
    profiles_by_source: dict[str, dict] = {}
    for pfile in _json_files(pdir, "*.json"):
        if pfile.name.startswith("."):
            continue
        data = _load_json(pfile)
        if not isinstance(data, dict):
            continue
        src = data.get("source_config")
        if isinstance(src, str) and src.strip():
            profiles_by_source.setdefault(_path_key(src), {**data, "_profile_file": str(pfile)})

    found: list[tuple[str, Path, dict | None]] = []
    seen: set[str] = set()

    # 1) strata launch run configs
    for path in _json_files(ldir, "*.json"):
        name = path.name.lower()
        if name.endswith(".choices.json") or name.endswith(".bak"):
            continue
        _add_file(found, seen, "launch", path, profiles_by_source)

    # 2) install run configs (strata-<model>.json)
    for directory in idirs:
        for path in _json_files(directory, "strata-*.json"):
            if path.name.lower().endswith(".bak"):
                continue
            _add_file(found, seen, "install", path, profiles_by_source)

    # 3) profiles whose source config lives somewhere else entirely
    for src_key, pdata in profiles_by_source.items():
        _add_file(found, seen, "profile", Path(pdata["source_config"]), profiles_by_source)

    profiles: list[StrataProfile] = []
    used_keys: set[str] = set()
    for kind, path, pdata in found:
        meta = _read_run_config(path)
        if meta is None:
            continue
        host, port = DEFAULT_HOST, int(meta["port"])
        notes: list[str] = []
        profile_id = None
        if isinstance(pdata, dict):
            profile_id = pdata.get("id") if isinstance(pdata.get("id"), str) else None
            overrides = pdata.get("overrides") if isinstance(pdata.get("overrides"), dict) else {}
            if isinstance(overrides.get("host"), str) and overrides["host"].strip():
                host = overrides["host"].strip()
            op = _as_int(overrides.get("port"))
            if op and 1 <= op <= 65535:
                port = op
                if op != meta["port"]:
                    notes.append(f"端口由配置文件的 {meta['port']} 覆盖为 {op}")
        if host in _WILDCARD_HOSTS:
            host = DEFAULT_HOST
        key = f"{kind}:{path.stem}"
        if key in used_keys:
            suffix = 2
            while f"{key}#{suffix}" in used_keys:
                suffix += 1
            key = f"{key}#{suffix}"
        used_keys.add(key)
        profiles.append(StrataProfile(
            key=key,
            source=kind,
            config_path=str(path),
            model=str(meta["model"]),
            host=host,
            port=port,
            context=meta["context"],
            vision=bool(meta["vision"]),
            api_key=str(meta["api_key"] or ""),
            launcher=_find_launcher(path) if kind == "install" else "",
            profile_id=profile_id,
            notes=notes,
        ))
    return profiles


def profile_choices(profiles: list[StrataProfile] | None = None) -> list[str]:
    """Values of the config node's dropdown: auto-detect first, then every discovered config."""
    items = discover_profiles() if profiles is None else profiles
    return [AUTO_LABEL, *(p.key for p in items)]


def find_profile(key: str, profiles: list[StrataProfile] | None = None) -> StrataProfile | None:
    """The discovered profile named by a dropdown value, or None for auto-detect / unknown values."""
    if not key or key == AUTO_LABEL or key == AUTO_KEY:
        return None
    items = discover_profiles() if profiles is None else profiles
    for profile in items:
        if profile.key == key:
            return profile
    return None

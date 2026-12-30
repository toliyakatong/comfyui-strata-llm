"""ComfyUI nodes for calling the LLM served by Strata.

Two nodes:

* ``StrataConfig`` ("Strata 配置") - picks a Strata run configuration / saved profile (or auto-detects the
  running service), and holds the per-request limits: max context and max output tokens.
* ``StrataChat`` ("Strata 推理") - takes text and an optional image, calls Strata's OpenAI-compatible
  ``/v1/chat/completions`` and can unload the model when the inference is done.

Only the ComfyUI node classes and pure helpers live here; HTTP and config discovery are in ``strata_llm``.
"""
from __future__ import annotations

import json
import time
from typing import Any

from .strata_llm import discovery, service
from .strata_llm.client import (
    CHAT_TIMEOUT_S,
    UNLOAD_WAIT_S,
    StrataClient,
    StrataError,
    normalize_root,
)
from .strata_llm.images import image_to_png_list, png_data_url

LOG_PREFIX = "[comfyui-strata-llm]"

#: Extra tokens kept free on top of Strata's own 8-token margin (CTX_SLACK in serve/server_parts/base.py).
MAX_TOKEN_MARGIN = 16

EFFORT_CHOICES = ["auto", "off", "low", "high", "xhigh"]

IMAGE_INSTRUCTION = (
    "可选图像输入。支持单张 [1,H,W,C] 或批次 [B,H,W,C]（每个批次帧作为一张独立图片发送，"
    "单次最多 16 张）；服务需以启用 vision 的配置启动。"
)

#: Largest seed accepted: ComfyUI's usual 64-bit unsigned seed range (2**64 - 1).  The Strata engine parses
#: ``seed=`` as an unsigned 64-bit integer (its log prints ``seed=%llu``), so the whole range fits.
SEED_MAX = 0xFFFFFFFFFFFFFFFF


def _log(message: str) -> None:
    print(f"{LOG_PREFIX} {message}", flush=True)


def _status_context(status: dict) -> int | None:
    """The context window the running service reports (tokens), or None."""
    candidates: list[Any] = []
    context = status.get("context")
    if isinstance(context, dict):
        candidates += [context.get("native"), context.get("max_positions")]
    candidates += [status.get("cache_max_tokens"), status.get("max_context")]
    for value in candidates:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
    return None


def _status_vision(status: dict) -> bool:
    vision = status.get("vision")
    if isinstance(vision, dict):
        return bool(vision.get("enabled"))
    return bool(vision)


def _build_messages(text: str, system_prompt: str, images_png: list[bytes]) -> list[dict]:
    messages: list[dict] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    if not images_png:
        user_content: Any = text
    else:
        parts: list[dict] = []
        if text and text.strip():
            parts.append({"type": "text", "text": text})
        for png in images_png:
            parts.append({"type": "image_url", "image_url": {"url": png_data_url(png)}})
        user_content = parts
    messages.append({"role": "user", "content": user_content})
    return messages


class StrataConfig:
    """配置节点：选择 Strata 配置，设置最大上下文与最大输出 Token。"""

    CATEGORY = "Strata"
    FUNCTION = "build"
    RETURN_TYPES = ("STRATA_CONFIG", "STRING")
    RETURN_NAMES = ("config", "summary")
    DESCRIPTION = (
        "Strata 配置节点：选择一个 Strata 配置（自动发现 launch/install/profiles，或自动检测当前运行的服务），"
        "并设置本次请求的最大上下文与最大输出 Token。所选配置指向本机且服务未启动时，推理节点会自动拉起它。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        choices = discovery.profile_choices()
        return {
            "required": {
                "strata_config": (choices, {
                    "default": discovery.AUTO_LABEL,
                    "tooltip": "要使用的 Strata 配置。自动发现自 %LOCALAPPDATA%\\Strata\\launch、"
                               "settings.json 里的安装目录（install\\strata-*.json）以及已保存的 profiles；"
                               "第一项为自动检测当前运行在 127.0.0.1:8080 的服务。"
                               "服务未启动时：选择了具体配置会自动拉起；「自动检测」不知道要启动哪个配置，只能手动启动。"
                               "新配置需刷新节点定义/重启 ComfyUI 后出现。",
                }),
                "max_context": ("INT", {
                    "default": 32768, "min": 256, "max": 4194304, "step": 256,
                    "tooltip": "最大上下文（tokens）。实际生效值 = min(max_context, 所选配置的 --max-context, 服务上报的上下文)；"
                               "输入（含图像）与输出之和不会超过它。",
                }),
                "max_output_tokens": ("INT", {
                    # min must be a multiple of step: ComfyUI snaps typed values to
                    # min + k * step, so min=1 with step=128 turned 8192 into 8193.
                    "default": 4096, "min": 64, "max": 1048576, "step": 64,
                    "tooltip": "最大输出 Token（对应 Strata 请求的 max_tokens，包含思考过程的 token）；"
                               "按 64 步进（64 的倍数），上下文余量不足时会自动收缩到余量。",
                }),
                "reasoning_effort": (EFFORT_CHOICES, {
                    "default": "auto",
                    "tooltip": "思考强度（对应 Strata 请求的 reasoning_effort，Qwen4 支持 off/low/high/xhigh）。"
                               "auto = 不发送该字段，沿用 Strata 服务/配置的默认值。",
                }),
                "base_url": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "可选：覆盖服务地址，如 http://127.0.0.1:8080（也可带 /v1）。"
                               "留空 = 使用所选配置的 host:port（自动检测时为 127.0.0.1:8080）。",
                }),
                "api_key": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "可选：Strata 启用 API key 时填写。留空 = 尝试使用所选配置里写的 api_key（没有则不带鉴权）。",
                }),
            }
        }

    def build(self, strata_config, max_context, max_output_tokens, reasoning_effort="auto",
              base_url="", api_key=""):
        max_context = int(max_context)
        max_output_tokens = int(max_output_tokens)
        if max_context < 64:
            raise ValueError("max_context 过小：至少需要 64 tokens")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens 必须大于等于 1")

        profile: discovery.StrataProfile | None = discovery.find_profile(strata_config)
        override = str(base_url or "").strip()
        key_override = str(api_key or "").strip()

        if profile is None:
            url = override or discovery.DEFAULT_URL
            model = None
            config_context = None
            config_vision = None
            key = key_override
            config_path = ""
            launcher = ""
            profile_key = discovery.AUTO_LABEL
            profile_source = "auto"
            notes: list[str] = []
        else:
            url = override or profile.base_url
            model = profile.model
            config_context = profile.context
            config_vision = bool(profile.vision)
            key = key_override or profile.api_key
            config_path = profile.config_path
            launcher = profile.launcher
            profile_key = profile.key
            profile_source = profile.source
            notes = list(profile.notes)

        try:
            root = normalize_root(url)
        except StrataError as exc:
            raise ValueError(str(exc)) from None

        effort = str(reasoning_effort or "auto").strip().lower()
        if effort not in EFFORT_CHOICES:
            raise ValueError(f"reasoning_effort 无效：{reasoning_effort!r}（可选 {', '.join(EFFORT_CHOICES)}）")

        context_limit = max_context if config_context is None else min(max_context, int(config_context))

        payload = {
            "profile_key": profile_key,
            "profile_source": profile_source,
            "profile_id": profile.profile_id if profile is not None else None,
            "config_path": config_path,
            "model": model,
            "base_url": root,
            "api_key": key,
            "config_context": config_context,
            "max_context": max_context,
            "max_output_tokens": max_output_tokens,
            "context_limit": context_limit,
            "reasoning_effort": effort,
            "vision": config_vision,
            "launcher": launcher,
        }

        lines = [f"配置: {profile_key}"]
        if profile is None:
            lines.append("模型: 运行时从服务获取")
            lines.append(f"服务地址: {root}")
            lines.append("服务上下文: 运行时从服务获取")
            lines.append(f"请求上下文上限: {context_limit}（max_context）")
        else:
            lines.append(f"模型: {model}")
            lines.append(f"服务地址: {root}")
            lines.append(f"配置上下文: {config_context if config_context else '配置文件中未写入'}")
            lines.append(
                f"请求上下文上限: {context_limit}（max_context={max_context}"
                + (f"，配置上限={config_context}" if config_context else "") + "）"
            )
            lines.append(f"视觉输入: {'配置已启用 → 运行时确认' if config_vision else '配置未启用'}")
            lines.append(f"配置文件: {config_path}")
        if notes:
            lines += [f"备注: {note}" for note in notes]
        lines.append(f"最大输出: {max_output_tokens} tokens（含思考，受上下文余量约束）")
        lines.append(f"思考强度: {'服务默认 (auto)' if effort == 'auto' else effort}")
        lines.append(f"API Key: {'已配置' if key else '未使用'}")
        if profile is None:
            lines.append("自动启动: 不可用（「自动检测」不知道要启动哪个配置；请选具体配置或手动启动 Strata）")
        else:
            lines.append("自动启动: 服务未运行时按此配置自动拉起（本机地址时）")
        return (payload, "\n".join(lines))


class StrataChat:
    """运行节点：向 Strata 服务发起一次对话推理（文本 + 可选图像），可选推理后卸载模型。"""

    CATEGORY = "Strata"
    FUNCTION = "run"
    # Output node: a workflow with just "Strata 配置 + Strata 推理" can be queued on its own (the reply is also
    # printed to the console); connect text/reasoning to a preview/save node to show it in the UI.
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "reasoning", "info")
    OUTPUT_TOOLTIPS = (
        "模型回答正文（choices[0].message.content）",
        "模型思考过程（choices[0].message.reasoning_content），思考关闭时为空",
        "本次调用的 JSON 信息（模型、token 用量、上下文上限、耗时、卸载结果等）",
    )
    DESCRIPTION = (
        "Strata 推理节点：连接「Strata 配置」节点，输入文本与可选图像，调用 Strata 的 /v1/chat/completions。"
        "服务未启动时按所选配置自动拉起；推理完成后可选卸载模型（若服务是本插件拉起的，还会停止服务进程），"
        "为后续节点腾出显存与内存。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "config": ("STRATA_CONFIG", {
                    "tooltip": "连接「Strata 配置 (Strata Config)」节点的 config 输出。",
                }),
                "text": ("STRING", {
                    "default": "", "multiline": True, "dynamicPrompts": False,
                    "tooltip": "文本输入（提示词/问题）。与 image 至少提供一个。支持 ComfyUI 的字符串连线输入。",
                }),
                "unload_after": ("BOOLEAN", {
                    "default": True,
                    "label_on": "推理后释放（卸载+停服务）",
                    "label_off": "推理后保留模型",
                    "tooltip": "开启：本次推理结束（无论成功失败）后先调用 Strata 的 /unload 卸载模型、视觉编码器，释放显存和模型内存；"
                               "如果这个 Strata 服务是本插件自动拉起的，随后还会停止该服务进程，释放剩余内存与端口"
                               "（下次运行时会重新拉起，冷启动较慢）。用户自己启动的 Strata 只会被卸载模型，不会被杀进程。"
                               "关闭：模型与服务保持运行，供后续推理直接复用。",
                }),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": IMAGE_INSTRUCTION}),
                "system_prompt": ("STRING", {
                    "default": "", "multiline": True, "dynamicPrompts": False,
                    "tooltip": "可选：系统提示词（system 消息）。留空则不发送 system 消息。",
                }),
                "seed": ("INT", {
                    # min 0 / step 1: any integer is exact (ComfyUI snaps to min + k * step).
                    "default": 0, "min": 0, "max": SEED_MAX, "step": 1,
                    "control_after_generate": True,
                    "tooltip": "随机种子（Strata 请求的 seed）。0 = 不发送 seed 字段，沿用服务/引擎默认；"
                               "1..18446744073709551615（64 位无符号整数，与 ComfyUI 其他 seed 控件范围一致）= 固定种子："
                               "相同输入 + 相同 seed 输出可复现，只改 seed 即可得到不同输出。"
                               "旁边的 control 控件可设为 randomize，让每次运行自动换 seed。",
                }),
            },
        }

    def run(self, config, text, unload_after, image=None, system_prompt="", seed=0):
        started = time.time()
        cfg = self._require_config(config)
        text = "" if text is None else str(text)
        system_prompt = "" if system_prompt is None else str(system_prompt)

        if isinstance(seed, bool):
            raise ValueError("seed 必须是整数")
        try:
            seed_value = int(seed if seed is not None else 0)
        except (TypeError, ValueError):
            raise ValueError("seed 必须是整数") from None
        if seed_value < 0 or seed_value > SEED_MAX:
            raise ValueError(f"seed 超出范围：{seed_value}（允许 0..{SEED_MAX}，0 表示不发送 seed）")
        seed_arg = seed_value or None

        images = image_to_png_list(image) if image is not None else []
        if not text.strip() and not images:
            raise ValueError("没有可发送的内容：请在 text 中输入文本，或通过 image 连接图像")

        client = StrataClient(cfg["base_url"], cfg.get("api_key") or "")
        # Probe /v1/status; when nothing answers, start Strata from the selected config and wait for it.
        status, auto_started = service.ensure_running(cfg, client, _log)
        server_model = status.get("model") or cfg.get("model")
        if not server_model:
            raise StrataError("无法确定 Strata 服务的模型名：/v1/status 未返回 model")
        server_ctx = _status_context(status)
        server_vision = _status_vision(status)
        if images and not server_vision:
            raise StrataError(
                "当前 Strata 服务未启用图像输入（vision），无法发送 image："
                "请用启用 --vision 的配置启动 Strata，或不连接 image 输入。"
            )

        notes: list[str] = []
        config_ctx = cfg.get("config_context")
        if isinstance(config_ctx, int) and config_ctx > 0 and server_ctx and config_ctx != server_ctx:
            note = f"所选配置上下文 {config_ctx} 与服务上报的 {server_ctx} 不一致，按较小值约束"
            notes.append(note)
            _log(note)

        contexts = [value for value in (server_ctx, config_ctx, cfg.get("max_context"))
                    if isinstance(value, int) and not isinstance(value, bool) and value > 0]
        context_limit = min(contexts) if contexts else 32768

        messages = _build_messages(text, system_prompt, images)
        effort = str(cfg.get("reasoning_effort") or "auto").strip().lower()
        effort_arg = None if effort in ("", "auto") else effort

        # ---- exact prompt size (images included) through Strata's own tokenizer -------------
        max_output = int(cfg.get("max_output_tokens") or 4096)
        prompt_tokens: int | None = None
        try:
            prompt_tokens = client.tokenize(messages, reasoning_effort=effort_arg)
        except Exception as exc:  # noqa: BLE001 - the real request will report the authoritative error
            notes.append(f"tokenize 预检不可用（由服务端约束输出上限）：{exc}")
            _log(f"tokenize 预检失败，跳过上下文预算检查：{exc}")

        max_tokens = max_output
        if prompt_tokens is not None:
            available = context_limit - prompt_tokens - MAX_TOKEN_MARGIN
            if available < 1:
                raise ValueError(
                    f"输入共 {prompt_tokens} tokens（含图像），超出最大上下文 {context_limit}："
                    f"扣除 {MAX_TOKEN_MARGIN} tokens 余量后没有输出空间。"
                    f"请缩短 text、减少/缩小 image，或调大「Strata 配置」节点的 max_context"
                    + (f"（服务上下文上限 {server_ctx}）" if server_ctx else "") + "。"
                )
            if max_tokens > available:
                note = f"max_output_tokens {max_tokens} 超出上下文余量，本次按 {available} 发送"
                notes.append(note)
                _log(note)
                max_tokens = available

        _log(
            f"推理请求 → {cfg['base_url']} | 配置={cfg.get('profile_key')} | 模型={server_model} | "
            f"上下文上限={context_limit} | prompt={prompt_tokens if prompt_tokens is not None else '未知'} | "
            f"max_tokens={max_tokens} | 图像={len(images)} | 思考={effort_arg or '默认'} | "
            f"seed={seed_arg if seed_arg is not None else '默认'}"
        )

        unload_info: dict[str, Any] = {"requested": bool(unload_after), "ok": None, "status": None,
                                       "error": None, "service_stopped": None}
        plugin_owned = service.is_owned(client.root)
        result: dict[str, Any] | None = None
        try:
            result = client.chat(
                messages,
                max_tokens=max_tokens,
                model=server_model,
                reasoning_effort=effort_arg,
                seed=seed_arg,
                timeout=CHAT_TIMEOUT_S,
            )
        finally:
            if unload_after:
                self._unload(client, unload_info)
                # A Strata started by this plugin is stopped as well: frees the remaining server memory
                # and the port.  A service that was already running before the plugin saw it is left alive.
                if service.stop_owned(client.root):
                    unload_info["service_stopped"] = True
                    _log("已停止由本插件启动的 Strata 服务进程（释放剩余内存与端口；下次运行时将重新拉起）")
                else:
                    unload_info["service_stopped"] = False

        content = result["content"]
        reasoning = result["reasoning"]
        finish_reason = result.get("finish_reason")
        if not content.strip() and finish_reason == "length":
            note = ("模型把 max_output_tokens 用完时仍处于思考阶段，正文为空；"
                    "可调大 max_output_tokens 或降低 reasoning_effort（如 low / off）")
            notes.append(note)
            _log(f"警告：{note}")

        usage = result.get("usage") or {}
        reasoning_tokens = None
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reasoning_tokens = details.get("reasoning_tokens")

        info = {
            "model": result.get("model") or server_model,
            "profile": cfg.get("profile_key"),
            "base_url": cfg.get("base_url"),
            "context_limit": context_limit,
            "max_context": cfg.get("max_context"),
            "config_context": config_ctx,
            "server_context": server_ctx,
            "max_output_tokens": max_output,
            "effective_max_tokens": max_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": reasoning_tokens,
            "finish_reason": finish_reason,
            "reasoning_effort": effort_arg or "default",
            "seed": seed_arg,
            "images": len(images),
            "elapsed_s": round(time.time() - started, 2),
            "service": {"auto_started": auto_started, "plugin_owned": plugin_owned},
            "unload": unload_info,
            "usage": usage,
            "timings": result.get("timings"),
            "notes": notes,
        }
        _log(
            f"完成 | prompt={prompt_tokens} completion={usage.get('completion_tokens')} "
            f"finish={finish_reason} 用时={info['elapsed_s']}s "
            f"卸载={'开启(' + str(unload_info['status']) + ')' if unload_after else '关闭'}"
        )
        return (content, reasoning, json.dumps(info, ensure_ascii=False, indent=2))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _require_config(config: Any) -> dict:
        if not isinstance(config, dict) or not config.get("base_url"):
            raise ValueError("config 输入无效：请连接「Strata 配置 (Strata Config)」节点的 config 输出")
        return config

    @staticmethod
    def _unload(client: StrataClient, unload_info: dict[str, Any]) -> None:
        try:
            status = client.unload(wait_s=UNLOAD_WAIT_S)
        except Exception as exc:  # noqa: BLE001 - unloading is reported in info, never masks the answer
            unload_info.update(ok=False, status="error", error=str(exc))
            _log(f"警告：推理后卸载模型失败：{exc}")
            return
        if status in ("unloaded", "not loaded"):
            unload_info.update(ok=True, status=status)
            _log(f"推理后已卸载模型（status={status}）")
            return
        detail = {
            "unsupported": "该服务不支持卸载模型（例如 mock 引擎）",
            "busy": "服务正忙，模型未卸载",
        }.get(status, f"服务返回 status={status}")
        unload_info.update(ok=False, status=status, error=detail)
        _log(f"警告：推理后卸载模型未成功：{detail}")


NODE_CLASS_MAPPINGS = {
    "StrataConfig": StrataConfig,
    "StrataChat": StrataChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StrataConfig": "Strata 配置 (Strata Config)",
    "StrataChat": "Strata 推理 (Strata Chat)",
}

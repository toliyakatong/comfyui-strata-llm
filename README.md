# comfyui-strata-llm

以 ComfyUI 节点的方式调用 [Strata](https://github.com/Niko1221/Strata) 本地服务提供的 LLM（OpenAI 兼容接口 `/v1/chat/completions`）。

提供两个节点：

| 节点 | 标识 | 作用 |
| --- | --- | --- |
| **Strata 配置 (Strata Config)** | `StrataConfig` | 选择 Strata 配置（自动发现 launch / install / profiles，或自动检测当前运行的服务），设置最大上下文、最大输出 Token 等请求限制 |
| **Strata 推理 (Strata Chat)** | `StrataChat` | 输入文本 + 可选图像，发起推理；服务未启动时按所选配置自动拉起；可选择推理完成后释放（卸载模型，若服务由本插件拉起则连服务进程一起停止） |

无额外 pip 依赖：只使用 Python 标准库，以及 ComfyUI 自带的 `numpy` / `Pillow` / `torch`（仅处理图像输入时用到）。

---

## 安装

把整个 `comfyui-strata-llm` 文件夹复制到 ComfyUI 的 `custom_nodes` 目录（本机为 `E:\ComfyUI-aki-v3\ComfyUI\custom_nodes\comfyui-strata-llm`），重启 ComfyUI 即可。

> 目录里的 `.tracking` 文件是给 ComfyUI-Manager 看的清单（列出插件包含的文件，一行一个），让 Manager 把它识别为正常的本地安装而不是“需重装的损坏节点”。它不会让 Manager 接管更新（本插件不在 Manager 的注册表里），升级仍靠覆盖复制文件；若增删了插件文件，可同步更新这个清单（不更新也不影响功能与告警状态）。

节点会出现在右键菜单的 **Strata** 分类下：

- `Strata 配置 (Strata Config)`
- `Strata 推理 (Strata Chat)`

> 依赖 Strata 终端/安装（`strata.py serve`、`/v1/status`、`/v1/chat/completions`、`/v1/tokenize`、`/unload`，Strata 0.1.93 / terminal 0.2.x 已验证）。插件按所选配置自动启动和停止它自己拉起的 Strata 进程；用户已经手动启动的 Strata 只会被卸载模型，不会被杀进程。

---

## 使用流程

1. 右键 `Strata → Strata 配置`，添加配置节点：
   - `strata_config` 选择要使用的 Strata 配置（或保持"自动检测"）；
   - `max_context` 设置最大上下文（默认 32768）；
   - `max_output_tokens` 设置最大输出 Token（默认 4096，含思考 Token）。
2. 右键 `Strata → Strata 推理`，添加运行节点：
   - 把配置节点的 `config` 输出连到运行节点的 `config` 输入；
   - 在 `text` 里输入文本；需要图像时，把图像（`IMAGE`）连到可选的 `image` 输入；
   - `unload_after` 选择推理完成后是否释放（默认开启：推理后释放（卸载+停服务））。
3. 把 `text`（或 `reasoning` / `info`）接到文本预览/保存节点，然后 Queue。`Strata 推理` 本身是输出节点，单独放这两个节点也可以直接 Queue——结果会打印到 ComfyUI 控制台，`info` 里有完整的调用信息。

运行时的完整流程（`unload_after` 开启时）：

```
探测 /v1/status
 ├─ 有响应 ────────────────────────────────► 直接推理（该服务不是本插件启动的）
 └─ 连不上 ─► 按所选配置自动启动 Strata（等待就绪）─► 推理
                                                        │
                          推理结束（成功或异常）◄────────┘
                                                        │
                                  POST /unload 卸载模型（释放显存 + 模型内存）
                                                        │
                         ┌──────────────────────────────┴───────────────────────────┐
                         │ 服务是本插件启动的：停止服务进程（释放剩余内存与端口）     │ 用户手动启动的服务：只卸载模型，进程保留
                         └──────────────────────────────────────────────────────────┘
```

不需要预先启动 Strata：只要在配置节点里选中了一个具体配置，第一次运行时会自动拉起；不需要手动关：`unload_after` 开启时推理结束会自动卸载并（若是插件拉起的）停止服务。

---

## 节点参数

### Strata 配置 (StrataConfig)

输入：

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `strata_config` | 下拉 | 自动检测（当前运行的服务） | 选择 Strata 配置。列表由插件启动/刷新节点定义时扫描得到（见下文"配置发现"）。选择具体配置时支持自动拉起；"自动检测"不知道要启动哪个配置，服务没启动时只能手动启动 |
| `max_context` | INT | 32768 | 最大上下文（tokens）。实际生效值 = min(本值, 所选配置的 `--max-context`, 服务 `/v1/status` 上报的上下文) |
| `max_output_tokens` | INT | 4096 | 最大输出 Token，对应请求的 `max_tokens`（**包含思考过程**）。上下文余量不足时自动收缩 |
| `reasoning_effort` | 下拉 | `auto` | 思考强度：`auto` / `off` / `low` / `high` / `xhigh`（对应 Strata 请求的 `reasoning_effort`，Qwen4 的档位）。`auto` 不发送该字段，沿用服务/配置的默认值（当前配置为 `high`） |
| `base_url` | STRING | 空 | 可选：覆盖服务地址，如 `http://127.0.0.1:8080`（带 `/v1` 也可以）。留空 = 用所选配置的 `host:port`；自动检测时为 `127.0.0.1:8080`。自动拉起的 `--port` 也取自这里 |
| `api_key` | STRING | 空 | 可选：Strata 启用 API key 时填写。留空 = 使用所选配置里的 `api_key`（没有则不带鉴权） |

输出：

- `config`（类型 `STRATA_CONFIG`）：传给运行节点。
- `summary`（STRING）：当前选择的人类可读摘要（配置、模型、地址、上下文、自动启动可用性、视觉支持、备注等）。

### Strata 推理 (StrataChat)

输入：

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `config` | `STRATA_CONFIG` | 必填 | 连接"Strata 配置"节点的 `config` 输出 |
| `text` | STRING（多行） | 空 | 文本输入。可连入其它节点的字符串；与 `image` 至少提供一个 |
| `unload_after` | BOOLEAN | 开启 | 开启 = 推理后释放（卸载+停服务）：先 `POST /unload` 卸载模型/视觉编码器；如果该 Strata 是本插件自动拉起的，再停止服务进程。关闭 = 保留模型与服务，供后续推理复用 |
| `image` | `IMAGE`（可选） | 无 | 图像输入。支持单张 `[1,H,W,C]` 或批次 `[B,H,W,C]`，每个批次帧作为一张独立图像发送，单次最多 16 张（环境变量 `STRATA_MAX_IMAGES` 可调） |
| `system_prompt` | STRING（可选，多行） | 空 | 可选 system 消息；留空不发送 |
| `seed` | INT（可选） | 0 | 随机种子，对应 Strata 请求的 `seed`（须为正整数才发给引擎）。`0` = 不发送 `seed` 字段，沿用服务/引擎默认；`1..18446744073709551615`（64 位无符号整数，与 ComfyUI 其他 seed 控件范围一致）= 固定种子：相同输入 + 相同 seed 输出可复现，只改 seed 即可得到不同输出。带 ComfyUI 标准的 control 控件（fixed / randomize / increment / decrement），设为 `randomize` 时每次运行自动换 seed。 |

输出：

| 输出 | 类型 | 说明 |
| --- | --- | --- |
| `text` | STRING | 模型回答正文（`choices[0].message.content`） |
| `reasoning` | STRING | 模型思考过程（`reasoning_content`）；思考关闭时为空 |
| `info` | STRING | JSON：模型、`profile`、`base_url`、`context_limit`、`max_output_tokens` / `effective_max_tokens`、`prompt_tokens`、`completion_tokens`、`reasoning_tokens`、`finish_reason`、`seed`、`elapsed_s`、`service`（`auto_started` / `plugin_owned`）、`unload`（`ok` / `status` / `error` / `service_stopped`）、`notes` 等 |

---

## 配置发现（`strata_config` 下拉）

插件只读扫描以下位置，不写任何文件，解析失败的文件会被跳过：

1. `%LOCALAPPDATA%\Strata\launch\*.json`（跳过 `*.choices.json` 和 `*.bak`）——`strata launch` 写下的运行配置；若 `%APPDATA%\Strata\profiles\launch-<name>.json` 存在，则合并其中的 `host` / `port` 覆盖。下拉中显示为 `launch:<文件名>`。
2. `%APPDATA%\Strata\settings.json` 里 `installs` 列出的安装目录下的 `strata-*.json`——`setup` 写下的运行配置；显示为 `install:<文件名>`。
3. `%APPDATA%\Strata\profiles\*.json` 中 `source_config` 不在上述两处的配置；显示为 `profile:<文件名>`。

另外支持环境变量：`STRATA_HOME`（额外扫描 `<STRATA_HOME>\install`）、`STRATA_INSTALL_DIR`（额外安装目录）、`STRATA_PROFILE_DIR`（覆盖 profiles 目录）。

每个配置会解析：`model_name`、`--max-context`（也识别 `--max-ctx` / `--context`）、`--vision`、`port`、`api_key`、profiles 的 `host`/`port` 覆盖，以及配置文件里的 `cwd`（用于找到 Strata 终端目录和自带的 Python）。

当前机器扫到的结果：

- `launch:gsq-rco-iq3_xxs-abliterated-128k`（上下文 131072，端口 8080，启用 vision）
- `launch:gsq-rco-iq3_xxs-abliterated-256k`（上下文 262144，端口 8080，启用 vision）
- `launch:gsq-rco-iq3_xxs-abliterated-32k`（上下文 32768，端口 8080，启用 vision，配置默认 `max_tokens` 8192）
- `install:strata-qwen4-35b-a3b-gsq-rco-iq3_xxs-abliterated`（上下文 131072，端口 8080，启用 vision）
- `自动检测（当前运行的服务）`（运行时从 `/v1/status` 读取模型和上下文）

> 新增/删改 Strata 配置后，需要重启 ComfyUI 或执行"刷新节点定义"让下拉列表更新。已保存工作流引用了不存在的配置时，ComfyUI 会提示 `Value not in list`，重新选择即可。

---

## 行为说明

### 自动拉起 Strata

当推理节点探测 `GET /v1/status` 连不上（连接被拒/超时，不是 401 之类的 HTTP 错误）时：

- 仅当 `strata_config` 选择的是**具体配置**（`launch:` / `install:` / `profile:`）且目标地址是本机回环（`127.0.0.1` / `localhost` / `::1`）时才自动启动；选"自动检测"不会启动（不知道该用哪份配置），只报错并提示选择具体配置或手动启动。
- 启动命令的方式与 Strata 官方一致（不经过 `.bat`、不弹窗口、不打开浏览器）：
  - 终端里有 `strata.py`：`<终端 python> strata.py serve --profile <profile_id 或配置文件路径> --host 127.0.0.1 --port <端口>`。`launch:` / `profile:` 配置带 `profile_id` 时传 profile 名（这样 profiles 里的 host/port 等覆盖也会生效），`install:` 配置传配置文件路径。
  - 否则回退到 `<终端 python> serve/server.py --engine strata --config <配置文件> --host 127.0.0.1 --port <端口>`。
  - 终端目录取自所选配置文件里的 `cwd`（失效时尝试同级的 `terminal/current`），Python 为终端自带的 `python/python.exe`（Windows）。
- 启动后每 0.35 秒探测一次 `/v1/status`，直到有响应（此时 Strata 已完成引擎加载并输出 `ready:`）或超过超时（默认 900 秒，环境变量 `STRATA_START_TIMEOUT_S` 可调）。等待期间每 20 秒在控制台打印一行进度。
- 启动进程的标准输出/错误写入临时目录的日志文件：`%TEMP%\comfyui-strata-llm\strata-<host>-<port>.log`（脚本里也会打印路径）。进程提前退出或超时会报错，并附上退出码和日志末尾若干行；超时会结束该进程树。
- 环境变量 `STRATA_AUTO_START=0` 可关闭自动拉起，回到"只探测、连不上就报错"的行为。
- 高级/测试：`STRATA_START_COMMAND` 可覆盖启动命令（JSON 字符串数组，占位符 `{profile} {config} {port} {host} {python} {terminal}` 会被替换），例如 `["python.exe","strata.py","serve","--profile","{profile}","--port","{port}"]`。

### 推理后释放（`unload_after`）

- `unload_after = 开启` 时，节点在推理结束（**无论成功还是抛错**）后：
  1. 调用 `POST /unload?wait=60`（`Content-Type: application/json`，请求体 `{}`，不发送 `Origin`）——Strata 卸载模型与视觉编码器，释放显存和模型占用的内存。返回 `unloaded` 或 `not loaded` 记为成功；`busy`、`unsupported`（例如 mock 引擎）或网络错误记为失败并打印警告。
  2. 如果该 Strata 进程是**本插件自动拉起的**（包括本次启动的，或之前某次运行启动后一直保留的），再停止该服务进程树（Windows 用 `taskkill /T /F`，POSIX 用进程组 SIGTERM），释放剩余的服务内存与端口。`info.unload.service_stopped = true`。
  3. 如果该 Strata 是**用户事先手动启动的**（插件只是探测到它在运行），只执行第 1 步卸载模型，**不会**杀用户的服务进程；`info.unload.service_stopped = false`。
- 第 2 步即使 `/unload` 失败（例如 mock 的 `unsupported`）也会执行；卸载/停止的结果只写入 `info.unload` 与日志，**不会丢弃已经生成的 text**。
- `unload_after = 关闭`：不调用 `/unload`，也不停止服务，模型与服务保持运行；下次推理直接复用（快）。如果服务是本次自动拉起的，它仍然是"插件所有"，下次某个开启 `unload_after` 的推理节点结束后会被停止；ComfyUI 退出时插件也会通过 `atexit` 停掉自己启动的所有 Strata 进程，不留孤儿进程。
- 也就是说，"释放"分两层：`/unload` 释放模型（几十 GB 内存 + 显存），停止进程再释放服务本身（几百 MB 内存 + 端口）。后者只对插件自己启动的服务做，因为别人启动的进程不该被杀。
- 工作流里有多个推理节点时：如果希望多次推理之间不反复冷启动，把前面节点的 `unload_after` 关掉，只在最后一个节点（或真正要接扩散模型的那个节点）打开。

### 上下文与 Token 预算

- Strata 的上下文窗口在启动时由 `--max-context` 固定，**没有**按请求修改窗口的参数。因此 `max_context` 是插件侧的预算上限：`实际上下文上限 = min(max_context, 配置的 --max-context, 服务上报的上下文)`。它不会改变已加载模型的窗口，但能保证单次请求（输入 + 输出）不超过它。
- 发送推理前，插件先调用同一服务的 `/v1/tokenize`，用与正式请求相同的 messages 和思考强度精确计算 prompt token 数（**包含图像 token**）。
- 输出预算 `effective_max_tokens = min(max_output_tokens, 上下文上限 - prompt_tokens - 16)`（16 为在 Strata 自身 8 token 余量之外多留的安全余量）：
  - 若输入本身已超出上限、扣除余量后没有输出空间 → 节点报错并给出 token 数，提示缩短文本、减少图像或调大 `max_context`；
  - 若 `max_output_tokens` 大于剩余余量 → 自动收缩为余量，并记录在 `info.notes`。
- 若 `/v1/tokenize` 不可用或报错，插件不会中断推理，而是把 `max_output_tokens` 原样发出，由 Strata 服务端自己的 `fit_max_tokens` 机制约束（`info.prompt_tokens` 为 `null`）。注意这种情况下较小的 `max_context` 无法在客户端生效。
- `max_tokens` 包含思考过程的 token。Qwen4 默认 `high` 档思考，如果 `max_output_tokens` 太小，模型可能把额度全花在思考上：此时 `text` 为空、`finish_reason = length`，`info.notes` 与日志会提示调大 `max_output_tokens` 或降低 `reasoning_effort`（例如 `low` / `off`）。`reasoning` 输出仍会带上思考内容。
- 请求超时默认 1800 秒（冷启动 + prefill + 思考），可用环境变量 `STRATA_CHAT_TIMEOUT_S` 调整。

### 图像输入

- ComfyUI 的 `IMAGE` 张量逐帧转换为 PNG（0..1 浮点裁剪后转 8 位；支持灰度/RGB/RGBA，RGBA 丢弃 alpha），以 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` 作为 user 消息的内容部分发送，文本在前、图像在后。
- 目标服务必须启用 vision（`/v1/status` 的 `vision.enabled` 为真，配置中带 `--vision`）；否则在发送前给出明确报错。
- 目前本机的 128k / 256k / install 配置都启用了 `--vision`。

### 错误处理

服务连不上（且无法/未自动启动）、启动失败/超时、401（需要 API key）、400（例如 Strata 拒绝超长上下文）、推理超时等都会让节点报错，错误信息中保留关键细节，例如：

- `无法连接 Strata 服务（http://127.0.0.1:8080）：...（未自动启动：当前选择为「自动检测（当前运行的服务）」，不知道该启动哪个 Strata 配置；...）`
- `Strata 启动失败（进程退出，退出码 3）。命令：... 日志：...\n<日志末尾>`
- `启动 Strata 超时（900s），已结束该启动进程。命令：... 日志：...`
- `Strata 返回 HTTP 401：Strata 服务要求有效的 API Key（...）；请在「Strata 配置」节点填写 api_key`
- `输入共 N tokens（含图像），超出最大上下文 M：...`

---

## 文件结构

```
comfyui-strata-llm/
├── __init__.py              # 导出 NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS
├── nodes.py                 # StrataConfig / StrataChat 节点实现
├── strata_llm/
│   ├── __init__.py
│   ├── discovery.py         # 扫描 Strata 配置与 profiles（只读）
│   ├── client.py            # Strata HTTP 客户端（status / tokenize / chat / unload）
│   ├── service.py           # 自动拉起 Strata、跟踪插件启动的进程、推理后停止
│   └── images.py            # IMAGE 张量 -> PNG -> data URL
└── README.md
```

---

## 常见问题

- **Q：下拉里看不到某个配置？** 重启 ComfyUI 或刷新节点定义；确认配置文件在 README 列出的目录中，且是运行配置（`*.choices.json` 会被忽略）。
- **Q：第一次运行为什么慢？** 服务没启动时节点会自动拉起 Strata，引擎加载模型（约 20GB+ 权重）需要时间，默认最多等 900 秒；等待时控制台会打印进度与日志路径。之后同一轮里的推理就快了。
- **Q：`unload_after` 开着，为什么第二次运行又变慢了？** 因为插件拉起的服务在推理后被停掉了，下次运行需要重新拉起并加载模型。若想连续多次推理快一些，把前面节点的 `unload_after` 关掉，只留最后一个节点开启。
- **Q：为什么我手动启动的 Strata 在推理后没有被停掉？** 插件只停止自己拉起的进程；用户手动启动的服务只做 `/unload` 卸载模型（同样会释放显存和模型内存），服务进程保留。
- **Q：选了 256k 配置但服务实际跑的是 128k？** 插件按 `/v1/status` 上报的较小上下文约束，并在 `info.notes` 里记一条"所选配置上下文 … 与服务上报的 … 不一致"。
- **Q：`text` 为空但 `reasoning` 有内容？** 思考把 `max_output_tokens` 用完了，调大最大输出或降低 `reasoning_effort`。
- **Q：卸载失败？** 查看 `info.unload.status` / `error`：`busy` 表示服务当时仍有请求；`unsupported` 表示该引擎不支持卸载（mock 引擎测试时如此）；真实引擎正常返回 `unloaded` / `not loaded`。即使卸载返回 `unsupported`（mock），插件自己拉起的进程也会被停止。
- **Q：为什么"自动检测"总是连 8080？** 自动检测固定探测 `127.0.0.1:8080`；服务在别的端口时，选对应配置或填写 `base_url`。自动检测模式不会自动拉起服务。
- **Q：自动拉起用的是什么环境？** 所选配置文件里 `cwd` 指向的 Strata 终端自带的 Python（如 `E:\AI\strata\terminal\0.1.93\python\python.exe`）和 `strata.py`，与 `strata serve --profile ...` 一致；不依赖 ComfyUI 的 Python。
- **Q：为什么 `max_output_tokens` 填 8192 会被改成 8193（或 8065）？** ComfyUI 的数字控件会把输入吸附到 `min + k × step` 的格点上；早期版本 `min=1、step=128` 时 8192 不在格点上，最近的是 8193。现已改为 `min=64、step=64`，8192 可原样保留；旧工作流里存的 8193 加载后也会自动回到 8192。
- **Q：输入不变，怎么得到不同的输出？** 改 `Strata 推理` 节点的 `seed`（1..18446744073709551615，与 ComfyUI 其他 seed 控件一样支持 64 位长整数）再运行即可；也可以把 seed 旁的 control 控件设为 `randomize`，每次排队自动换 seed。相同输入 + 相同 seed 输出可复现。`seed=0`（默认）表示请求不带 `seed` 字段、完全沿用服务/引擎默认，旧工作流不受影响。seed 只影响采样，不计入上下文预算，`/v1/tokenize` 预检也不受它影响。

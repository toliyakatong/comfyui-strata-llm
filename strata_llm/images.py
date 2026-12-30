"""ComfyUI IMAGE tensor -> PNG bytes -> data: URL (what Strata's OpenAI endpoint accepts)."""
from __future__ import annotations

import base64
import io
import os


def max_images() -> int:
    raw = os.environ.get("STRATA_MAX_IMAGES", "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 16
    return value if value > 0 else 16


def _to_numpy(image):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - ComfyUI always ships numpy
        raise ValueError("处理图像输入需要 numpy（ComfyUI 自带）") from exc
    if hasattr(image, "detach"):            # torch.Tensor
        return image.detach().to("cpu").float().numpy()
    return np.asarray(image)


def image_to_png_list(image) -> list[bytes]:
    """Convert a ComfyUI IMAGE (torch tensor [B,H,W,C] in 0..1) into one PNG per frame.

    A 3-D [H,W,C] or 2-D [H,W] array is accepted as a single image as well.  The source tensor is
    never modified.  Returns an empty list only when ``image`` is None (callers check that first).
    """
    if image is None:
        return []
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - ComfyUI always ships both
        raise ValueError("处理图像输入需要 numpy 与 Pillow（ComfyUI 自带）") from exc

    array = _to_numpy(image)
    if array.ndim == 2:                       # [H,W]
        array = array[None, :, :, None]
    elif array.ndim == 3:                     # [H,W,C]
        array = array[None, :, :, :]
    elif array.ndim != 4:
        raise ValueError(f"不支持的图像张量形状 {tuple(array.shape)}：应为 [B,H,W,C]")
    if array.shape[-1] not in (1, 3, 4):
        raise ValueError(f"不支持的图像通道数 {array.shape[-1]}：应为 1（灰度）、3（RGB）或 4（RGBA）")
    count = int(array.shape[0])
    if count == 0:
        raise ValueError("图像批次为空")
    limit = max_images()
    if count > limit:
        raise ValueError(f"单次最多发送 {limit} 张图像，当前批次有 {count} 张；请先拆分批次")

    result: list[bytes] = []
    for index in range(count):
        frame = np.array(array[index], dtype=np.float32, copy=True)
        if frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
            raise ValueError(f"第 {index + 1} 张图像的尺寸为空")
        peak = float(np.nanmax(frame))
        if peak > 1.0:                        # already 0..255 values
            frame = frame / 255.0
        frame = np.nan_to_num(frame, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        frame = np.clip(frame, 0.0, 1.0)
        u8 = (frame * 255.0 + 0.5).astype(np.uint8)
        if u8.shape[-1] == 1:
            pil = Image.fromarray(u8[..., 0]).convert("RGB")
        else:
            pil = Image.fromarray(u8[..., :3])  # drop alpha, keep RGB
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG", compress_level=4)
        result.append(buffer.getvalue())
    return result


def png_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")

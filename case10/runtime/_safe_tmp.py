# -*- coding: utf-8 -*-
"""环境兜底：在 **任何 torch 导入之前** 执行本模块。

本机的 safe-delete 保护会拦截 `os.remove`（PermissionError WinError 5），
而 `tempfile` 判定可用临时目录的方式是「建一个文件再删掉」—— 删除被拦截 ⇒
`tempfile.gettempdir()` 抛 `FileNotFoundError: No usable temporary directory` ⇒
**`import torch` 连带整个求值/训练链路全部起不来**（numpy 不受影响，可正常导入）。

绕法：在 import torch 之前把 `tempfile.tempdir` 钉到一个已知可写的目录，
`gettempdir()` 就会直接返回它，不再做「建-删」探测。

用法（放在脚本 import 区的最前面，必须在任何 torch 导入之前）：

    import _safe_tmp  # noqa: F401  —— 必须早于 torch
"""
from __future__ import annotations

import os
from pathlib import Path

_TMPDIR = Path(__file__).resolve().parent / '.tmpdir'

try:
    _TMPDIR.mkdir(exist_ok=True)
    # 探测：确认这里真的可建文件（不删），否则换个名字再试
    _probe = _TMPDIR / '_probe.tmp'
    with open(_probe, 'wb') as _f:
        _f.write(b'ok')
except Exception:  # pragma: no cover - 兜底：退到另一个名字也不影响，交给上层报错
    pass

import tempfile  # noqa: E402

tempfile.tempdir = str(_TMPDIR)

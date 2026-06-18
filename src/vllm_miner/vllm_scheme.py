from __future__ import annotations

import sys

from akoya_vllm_miner.vllm.quantization import scheme as _impl

sys.modules[__name__] = _impl

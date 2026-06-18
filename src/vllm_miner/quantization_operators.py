from __future__ import annotations

import sys

from akoya_vllm_miner.vllm.dense import quantization_operators as _impl

sys.modules[__name__] = _impl

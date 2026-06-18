from __future__ import annotations

import sys

from akoya_vllm_miner.vllm.dense import graph_ops as _impl

sys.modules[__name__] = _impl

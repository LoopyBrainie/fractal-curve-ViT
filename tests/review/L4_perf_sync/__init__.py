"""L4 算力与显存同步 (Compute & Sync Discipline).

验证 V2 模块 forward 路径:

  - 零 .item() / .tolist() 隐式 CPU-GPU 同步
  - 零 cudaStreamSynchronize (cudaProfilerApi)
  - SDPA / Fused Kernel 激活 (Attention 路径)

模板入口: tests/review/L4_perf_sync/test_template_sync.py

debug 用途: extra_repr() 等调试方法允许 .tolist(),因为它不在
forward 路径中 — 通过命名约定(`def extra_repr`)区分 debug-only sync。
"""
"""三维审查测试包 (3-Dimensional Review Test Package).

新 Repo 验收与优化的三维审查矩阵:

  ┌───────────────────────────────────────────────────────────────┐
  │   L2 数学等价性  │  L3 图完整性  │  L4 算力与显存同步           │
  │   (Math)        │  (Graph)     │  (Perf & Sync)               │
  ├───────────────────────────────────────────────────────────────┤
  │ FP32 abs≤1e-5   │ Dynamo       │ 零 .item()/.tolist()         │
  │ BF16 rel≤1e-3   │ graph_break=0│ 零 cudaStreamSynchronize     │
  │ vs V1 oracle    │ Full Graph=1 │ SDPA / Fused Kernels         │
  └───────────────────────────────────────────────────────────────┘

每个迁移到 V2 的模块都必须通过 L2 / L3 / L4 三扇门才能被
`dev -> main` 存档;这是 V2 重写的"前瞻式"验收契约。

详见:
- tests/review/README.md               三维协议总览
- tests/review/L2_math_equivalence/   数学等价性
- tests/review/L3_graph_integrity/    Dynamo 图完整性
- tests/review/L4_perf_sync/          CPU-GPU 隐式同步
"""
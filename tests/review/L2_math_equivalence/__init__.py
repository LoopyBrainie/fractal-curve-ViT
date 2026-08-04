"""L2 数学等价性 (Mathematical Equivalence).

验证 V2 模块 forward 输出与 V1 baseline (pre-reconstruction-baseline-v1)
在同一输入、相同 dtype 下数值等价:

  - FP32: |v2 - v1|_max ≤ 1e-5   (绝对误差)
  - BF16: |v2 - v1|_max / |v1|_max ≤ 1e-3   (相对误差)

模板入口: tests/review/L2_math_equivalence/test_template_math.py
"""
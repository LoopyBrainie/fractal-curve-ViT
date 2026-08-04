"""运行时验证 — V2 constants + HilbertTopologyLUT buffer 注册.

执行:`python tests/review/L2_math_equivalence/verify_constants.py`
退出码:0 = PASS,非 0 = FAIL。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
_V1_WORKTREE = Path(tempfile.gettempdir()) / "fractal-curve-vit-v1-baseline"
sys.path.insert(0, str(_V1_WORKTREE / "src"))


def banner(label: str) -> None:
    print(f"\n=== {label} ===")


def check(cond: bool, msg: str) -> bool:
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    return cond


def main() -> int:
    import importlib.util
    import torch
    import fractal_curve_vit.core.constants as v2_c

    # 旁路 vit_pytorch/__init__.py(它会拉 torchvision);直接加载 constants.py
    spec = importlib.util.spec_from_file_location(
        "v1_constants",
        _V1_WORKTREE / "src/vit_pytorch/core/constants.py",
    )
    v1_c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1_c)

    failures = 0

    banner("Claim 1: TEMPERATURE_MIN docstring & value")
    if not check(v2_c.TEMPERATURE_MIN == 0.3, f"V2 TEMPERATURE_MIN={v2_c.TEMPERATURE_MIN} == 0.3"):
        failures += 1
    if not check(v1_c.TEMPERATURE_MIN == 0.3, f"V1 TEMPERATURE_MIN={v1_c.TEMPERATURE_MIN} == 0.3"):
        failures += 1
    import inspect
    sig = inspect.signature(v2_c.clamp_temperature)
    default_min = sig.parameters["min_val"].default
    if not check(default_min == 0.3, f"V2 clamp_temperature min_val default={default_min} == 0.3(签名默认值与常量一致)"):
        failures += 1
    doc = v2_c.clamp_temperature.__doc__ or ""
    if not check("0.3" in doc, "docstring 含 0.3(声明默认值与签名一致)"):
        failures += 1
    # 进一步:docstring 的 Args 段不应再以"默认 = 0.4"陈述当前默认值
    args_section = doc.split("Args:")[-1] if "Args:" in doc else doc
    if not check(
        "0.4" not in args_section,
        "docstring Args 段不再以 0.4 陈述默认(历史 bug 已修复;0.4 仅出现在修正说明段)",
    ):
        failures += 1
    if not check(v2_c.clamp_temperature(0.2) == 0.3, "clamp_temperature(0.2) == 0.3"):
        failures += 1
    if not check(v2_c.clamp_temperature(0.3) == 0.3, "clamp_temperature(0.3) == 0.3"):
        failures += 1
    if not check(v2_c.clamp_temperature(1.0) == 1.0, "clamp_temperature(1.0) == 1.0"):
        failures += 1

    banner("Claim 2: HilbertTopologyLUT buffer 注册")
    lut = v2_c.HilbertTopologyLUT()
    bufs = dict(lut.named_buffers())
    if not check("next_dir_table" in bufs, "named_buffers 含 next_dir_table"):
        failures += 1
    if not check("geom_map_table" in bufs, "named_buffers 含 geom_map_table"):
        failures += 1
    sd = lut.state_dict()
    if not check("next_dir_table" not in sd, "state_dict 不含 next_dir_table (persistent=False)"):
        failures += 1
    if not check("geom_map_table" not in sd, "state_dict 不含 geom_map_table (persistent=False)"):
        failures += 1
    try:
        lut.to("cpu")
        if not check(True, ".to('cpu') 不报错"):
            failures += 1
    except Exception as e:
        if not check(False, f".to('cpu') 报错: {e}"):
            failures += 1

    banner("Claim 2b: buffer clone 隔离(module-level 常量不被污染)")
    lut2 = v2_c.HilbertTopologyLUT()
    with torch.no_grad():
        lut2.next_dir_table.zero_()
    if not check(
        v2_c.NEXT_DIR_TABLE[0, 0].item() == 1,
        f"修改 buffer 后 NEXT_DIR_TABLE[0,0]={v2_c.NEXT_DIR_TABLE[0,0].item()} == 1",
    ):
        failures += 1

    banner("Claim 2c: 无 LRU Cache 装饰热路径")
    import re
    src_text = (_PROJECT_ROOT / "src/fractal_curve_vit/core/constants.py").read_text(encoding="utf-8")
    # 检查实际 decorator 使用,排除注释/docstring 中的提及
    decorator_hits = re.findall(r"^@lru_cache", src_text, flags=re.MULTILINE)
    import_hits = re.findall(r"^from functools import .*lru_cache", src_text, flags=re.MULTILINE)
    if not check(not decorator_hits, f"无 @lru_cache 装饰器(hits={decorator_hits})"):
        failures += 1
    if not check(not import_hits, f"无 from functools import lru_cache (hits={import_hits})"):
        failures += 1

    banner("Claim 2d: LUT 索引是 Tensor (非 Python dict)")
    sample = v2_c.NEXT_DIR_TABLE[0, 0]
    if not check(isinstance(sample, torch.Tensor), f"NEXT_DIR_TABLE[0,0] type={type(sample).__name__} == Tensor"):
        failures += 1

    print()
    if failures == 0:
        print("RESULT: PASS")
        return 0
    print(f"RESULT: FAIL ({failures} failures)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
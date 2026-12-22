# 源项目溯源分析

针对延迟项与 level/depth 命名歧异，对源项目 `fractal-curve-tokenizer` 的溯源。
源设计文档比三份迁移指导文档更细，是公式的真正出处。

## 1. level vs depth：图像分形深度的最终命名

**结论：图像分形深度最终敲定为 `max_level`（level）；per-token 深度是 `depths`（depth）。**

证据（当前源 new-main @ 56cf09e）：
- `LevelsInfo.max_level: int`（levels_info.py:203）——四叉树最大深度/路径长度 L 的规范属性。
  docstring 写 “D: max_depth（四叉树最大深度）”，但实际字段名是 `max_level`。
- `hilbert_patch.self.max_level`、`fractal_vit` 模型属性都用 `max_level`。
- per-token 量是 `depths`（LevelsInfo.depths property），与 `max_level` 区分。
- `depth_utils.py:273`：`compute_max_level = compute_max_depth`——**别名**，同一函数。
  函数名用 depth，但它设置/返回的属性语义是 level。

命名演变：设计文档（docs/02）用 `max_level`；depth_utils 引入 `compute_max_depth`
后又别名回 `compute_max_level` 以兼容。docstring/注释里的 “max_depth/深度” 是描述性遗留，
代码规范属性是 `max_level`。神经网络自身的“深度”（transformer depth=12）与分形 `max_level`
是两个不同概念，源用 level 指分形、depth 指 per-token 与网络层数，但函数名混用。

## 2. compute_max_level 公式的三个变体（floor/ceil 歧异根源）

| 出处 | 公式 | (224,224),4 |
|---|---|---|
| docs/02_data_structures FractalConfig | `int(log2(image_size // min_patch))`（整除后 floor） | 5 |
| depth_utils 模块 docstring | `floor(log2(min(H,W)/min_patch))`（实除 floor） | 5 |
| **depth_utils 实现（最终）** | `ceil(log2(min(H,W)/min_patch))`（实除 ceil） | **6** |

最终实现（depth_utils.py:108）：`max_depth = int(ceil(log2(min_dim/min_patch)))`，
可选 `round_to_pow2`（对齐 2 幂兼容 RoPE 子空间偶约束）+ `hard_limit` 钳制 + `max(0,·)`。
模块 docstring 的 floor 是陈旧错误。用户直觉（可计算最大分形深度、节约参数）与实现一致。
非方形取 `min(H,W)`。`max_level_limit=8` 是 FractalConfig 字段（hard_limit）。

## 3. 延迟项的真正出处

### alpha_M（R7-A AlphaModulator）
出处：`docs/superpowers/specs/2026-06-11-...-r7-design.md`（“α-4-Rev-B2 + Tanh” ship 决策）。
```
alpha_bounded = 2·tanh(alpha_raw/2) ∈ (−2,2)，alpha_raw 初始 0
rho = 1 + alpha_bounded·(H/H_max − 0.5)
rho = clamp(rho, min=EPS, max=2.0)   # R7-ORACLE Q4 用户决策 B：防御性安全网
M = rho · logit_scale
logits = MLP_head(pooled) · M
```
H/H_max 来自 splitter 归一化 Hilbert 索引。alpha_raw=0 → M=logit_scale（恒等）。
INVARIANTS 只点名 R7-A，公式在此 R7 设计文档。

### weighted 池化
出处：`fractal_vit._apply_pooling`（源默认 `pool="weighted"`，非 cls）。
```
w_i = split_prob_i · token_mask_i
z = Σ_i (w_i / Σ_j w_j) · x_i，分母 clamp(min=PROB_EPSILON)
```
split_probs 来自 splitter 的 probs（SplitResult.probs）。历史 Bug C：pool="cls"
无专属分支静默回退 mean（commit 9b4124a 加警告）。

### features_l（FPN 侧向）
出处：`hilbert_patch._build_fpn_features`。docstring 写 `FPN_l = Conv(Resize(FPN_{l-1})) + features_l`，
但**实现只 append Conv(Resize(prev))，不加 features_l**。侧向项是 docstring 遗留，源也未实现。
目标省略侧向项与源实现一致。

### DropPath
出处：`transformer_block` DropPath 类，`drop_path: float = 0.0` 默认 → Identity。
`x → x·mask/keep_prob`（stochastic depth）。默认 rate=0 即恒等，目标省略等价。

### 区域打分
出处：`multi_block_hmft_splitter._score_cells`（备选 HMFT splitter，非默认 H1SS）。
```
1. 空间池化 blocks.mean(dim=2) → [B,n_cells,C]
2. 3 通道几何：path(Hilbert 索引)+rot(sin)+area(h²)
3. GeometryEncoder [B,n_cells,3]→[B,n_cells,hidden]
4. 融合 concat[C||hidden]→linear→[B,n_cells,1]
5. Conv1D kernel=5 padding=2 沿 Hilbert 序（A1 局部性，恒等初始化）
```
默认 H1SS 接收外部 logits；打分头在备选 HMFT 里。SplitResult.probs/logits/mask_ste 承载分数。

### A4 熵损失 / R12
出处：`docs/superpowers/specs/2026-06-08-fractal-hilbert-vit-best-practice-design.md` §14.12。
```
L_total = L_task + α_tree·L_tree + α_skew·L_skew
L_tree = (1/(B·N)) Σ_b Σ_{i∈parents} max(0, max_{c∈children(i)} z_c − z_i)²   # hinge-squared
L_skew = D_KL(P_batch(d) ‖ Q_balanced(d))
Q_balanced(d) = 4^{-d} / Σ_{l=0}^{L_max} 4^{-l}
α_tree = 1.20，α_skew = 0.40（base，可学习，PoC 校准项）
```
INVARIANTS 的 R12_LAMBDA_TREE/SKEW=0.10 与设计 base 1.20/0.40 不同（不同校准/可学习）。

## 4. 发现的出处矛盾（需用户裁定）

1. **两套 A1–A6 公理**：docs/02 §2.4.3 是几何树公理（Coverage/Containment/Disjointness/
   TreeDepth/Monotonicity/Continuity）；INVARIANTS §1.7 是实现公理（HilbertConv/noGumbel/
   GumbelSTE/quota/K=8/<10K）。同名不同义。
2. **α_tree/α_skew**：设计 1.20/0.40 vs INVARIANTS 0.10/0.10。
3. **compute_max_level**：doc floor vs 实现 ceil。
4. **features_l**：docstring 有侧向项 vs 实现无。

## 5. 关键源设计文档索引

- `docs/02_data_structures.md`：FractalConfig（max_level 公式）、CoreSplitter 协议、几何公理。
- `docs/superpowers/specs/2026-06-08-fractal-hilbert-vit-best-practice-design.md`：主设计，§14.12 R12 损失。
- `docs/superpowers/specs/2026-06-11-...-r7-design.md`：R7-A AlphaModulator。
- `src/vit_pytorch/core/depth_utils.py`：compute_max_depth（=compute_max_level 别名）。
- `src/vit_pytorch/layers/splitters/multi_block_hmft_splitter.py`：_score_cells 区域打分。

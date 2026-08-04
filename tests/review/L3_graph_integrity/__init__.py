"""L3 图完整性 (Graph Integrity — Zero Graph Breaks).

验证 V2 模块 forward 路径在 torch._dynamo 下零图断裂:

  - graph_break_count == 0
  - 单一 Full Graph 捕获 (Single Captured Graph)

模板入口: tests/review/L3_graph_integrity/test_template_graph.py

关键约束 (来自 shape_stabilizer.py 既有契约):
  - 零 lru_cache 装饰热路径
  - 零 Python 字典查找 (如 `geom_map_table[dir, q]`)
  - 零 for b in self.buckets.tolist() 循环
"""
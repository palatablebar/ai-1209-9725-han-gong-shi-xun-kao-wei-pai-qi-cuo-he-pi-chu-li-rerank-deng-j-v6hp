> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# welder_bay_match — 焊工实训考位排期撮合批处理与重排等价引擎

`welder_bay_match` 是面向焊工特种作业实训考位（工位 / 试件 / 考官）排期撮合场景的纯 Python 3.11 标准库批处理与排序归约引擎。系统支持多实训中心分片接入、时间窗门禁、尾包填充零掩码、高精度 `Decimal` 规范键精确归约、版本化排序梯度步进、超时工位隔离，以及基于 SQLite WAL 的排期策略账本与乐观锁回滚冻结。

## 核心能力

- **乱序与切批不变**：通过 `(center_id, booth_code, coupon_grade, slot_id)` 规范键排序与高精度 `Decimal` 精确累积，保证逐条、微批（含尾包填充）、整批、乱序重排与多中心分片合并五态严格数值一致。
- **数据清洗与统计防护**：隔离 `-999` / 非有限传感器哨兵值，对空方差异方差施加以 `min_scale_floor` 为下界的保护，并采用锚点平移中心矩消除高基线偏移累积误差。
- **安全门控与长尾保留**：对排队超时及考官超负荷工位实施硬隔离，同时对高负荷临界考官及厚板试件候选保留降权参与排序。
- **策略版本账本与回滚冻结**：通过 SQLite WAL 事务维护规则版本、检查点权重、幂等批次摘要与审计流水；策略回滚或迟到撤回时自动冻结受影响批次，阻断陈旧累积态提交。
- **试算隔离与自适应切换**：候选新规可在不触碰正式账本的前提下并发试算，输出完整重排名次/权重与五态 parity；窗口控制器按厚板证据齐套、试算截止或临时加场截止由系统决定启用时刻，切换时过期旧票自动退回考点并留审计，千票试算实测约 0.1 秒、`tracemalloc` 峰值约 2.4 MiB（门限 1 秒 / 4 MiB）。

## 快速运行

```bash
# 运行全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端演示（含策略晋级、回滚冻结与五态对拍）
PYTHONPATH=src python3 -m welder_bay_match.cli demo

# 运行 O(N) 线性吞吐与内存基准测试
PYTHONPATH=src python3 -m welder_bay_match.cli bench --items 1500 --batch-size 50

# 运行异常与故障回放校验
PYTHONPATH=src python3 -m welder_bay_match.cli fault-replay

# 运行千票隔离试算 + 自适应启用 + 切换退票场景（含 1s/4MiB 门限）
PYTHONPATH=src python3 -m welder_bay_match.cli trial --items 1000 --batch-size 50

# 启动标准库 HTTP 服务（容器内监听 8000，Compose 映射宿主机 18414）
PYTHONPATH=src python3 -m welder_bay_match.cli serve --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up -d --build
curl http://127.0.0.1:18414/healthz
```

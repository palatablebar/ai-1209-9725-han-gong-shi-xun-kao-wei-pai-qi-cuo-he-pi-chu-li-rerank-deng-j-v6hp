# 接口与数据契约规范（SPEC）

## 输入票据模型（`ExamSlotTicket`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `slot_id` | `str` | 排期撮合票据唯一标识 |
| `center_id` | `str` | 实训中心分片标识 |
| `booth_code` | `str` | 焊接实训工位编号 |
| `coupon_grade` | `str` | 考核试件钢号与板厚规格 |
| `examiner_id` | `str` | 考官编号 |
| `event_ts_ms` | `int` | 排期事件毫秒时间戳 |
| `bay_capacity` | `float` | 工位可用容量指标 |
| `coupon_thickness_mm` | `float` | 试件板厚（mm） |
| `wait_elapsed_sec` | `float` | 候考排队与准备耗时（秒） |
| `examiner_load_ratio` | `float` | 考官并发监考负荷比 |
| `match_affinity` | `float` | 撮合适配目标分值 |
| `sample_weight` | `float` | 样本权重（非负） |
| `is_padding` | `bool` | 微批尾包填充标志 |

## HTTP API 契约

- `GET /healthz`：返回服务健康状态及当前激活策略版本与修订号。
- `GET /routes`：返回服务支持的所有路由列表。
- `GET /api/v1/academy/state`：返回当前激活策略版本、`revision`、`step_index`、四维排序权重向量及已提交/已冻结批次数。
- `POST /api/v1/academy/batches`：接收 `batch_id`、`tickets`、`window_start_ms`、`window_end_ms` 及可选 `policy_version`、`base_revision`、`micro_batch_size`、`pad_tail`，返回对账摘要；若版本陈旧、摘要冲突或批次已冻结返回 `409`，时间窗或结构校验失败返回 `422` 或 `400`。
- `POST /api/v1/academy/policies/rollback`：接收 `target_version`、`retract_batch_ids` 与 `reason`，将激活策略回滚至目标版本检查点并冻结被取代或撤回的批次。
- `GET /api/v1/academy/audit`：返回最新状态快照与按序列倒序的审计流水。

## CLI 子命令契约

- `python3 -m welder_bay_match.cli demo`：输出包含 `v1_batch`、`v2_batch`、`rollback`、`frozen_replay_blocked`、`five_way_parity` 与 `final_state` 的 JSON。
- `python3 -m welder_bay_match.cli bench --items 1500 --batch-size 50`：输出吞吐量、P95 批延迟与 `tracemalloc` 峰值内存。
- `python3 -m welder_bay_match.cli fault-replay`（别名 `fuzz`）：执行五态对拍、大偏移中心矩、哨兵隔离、未来时间窗拦截及回滚冻结验证。
- `python3 -m welder_bay_match.cli serve --host 0.0.0.0 --port 8000`：启动多线程标准库 HTTP 服务。

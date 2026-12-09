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
- `POST /api/v1/academy/policies/trial`：接收候选策略片段 `policy`（缺省用当前激活策略）、`tickets`、可选 `weights`、`step_index`、`micro_batch_size`、`verify_parity`；在**不写入正式账本**的前提下执行候选规则全量试算，返回完整重排工位榜（含 1-based `rank`、`score`、有效权重、`ranked/downweighted/quarantined/sentinel_filtered/padding` 状态）、票据对账计数，以及逐条/微批/整批/乱序/分片五态的摘要、权重与**名次序列**一致性报告；响应附带试算后账本版本（应保持不变）。结构校验失败返回 `422`，请求字段错误返回 `400`。
- `POST /api/v1/academy/policies/switch`：在同一请求内完成「隔离试算 → 窗口控制器激活决策 → 串行化发布候选策略 → 退回切换后过期旧票」。请求体含 `policy`、`tickets`（新规待重排票池）、可选 `old_tickets`、`now_ms`、`window_end_ms`、`late_grace_ms`、`old_batch_id`、`trial_window`（`start_ms/max_wait_ms/min_tickets/min_heavy_tickets/ad_hoc_deadline_ms/ad_hoc_min_tickets`）、`force`、`auto_activate`。决策未到期且未 `force` 时返回 `409` 与 `switched=false`（账本不变）；成功返回 `SwitchResult`（`decision`、`trial`、`state_before/after`、`returned_tickets`、`carried_ticket_ids`、`ledger_return_ids`）。
- `GET /api/v1/academy/ticket-returns?limit=`：返回按写入倒序的旧票退回流水（`ticket_returns` 表，含原/新策略版本、退回原因与时间戳）。

## CLI 子命令契约

- `python3 -m welder_bay_match.cli demo`：输出包含 `v1_batch`、`v2_batch`、`rollback`、`frozen_replay_blocked`、`five_way_parity` 与 `final_state` 的 JSON。
- `python3 -m welder_bay_match.cli bench --items 1500 --batch-size 50`：输出吞吐量、P95 批延迟与 `tracemalloc` 峰值内存。
- `python3 -m welder_bay_match.cli fault-replay`（别名 `fuzz`）：执行五态对拍、大偏移中心矩、哨兵隔离、未来时间窗拦截及回滚冻结验证。
- `python3 -m welder_bay_match.cli trial --items 1000 --batch-size 50`：运行确定性的千票隔离试算场景（注入 3 张罕见厚板票、虚拟时钟上的自适应激活时间线、截止/加场三条决策路径、真实账本上的策略切换与过期旧票退回），输出 `activation_timeline`、`alternative_activation_paths`、`budget`（`elapsed_ms` 与 `peak_memory_kib` 及 1000ms/4096KiB 门限判定）、`budget_trial`（含五态名次/权重 parity）、`switch` 与 `checks`；全部校验通过返回 0，否则返回 1。
- `python3 -m welder_bay_match.cli serve --host 0.0.0.0 --port 8000`：启动多线程标准库 HTTP 服务。

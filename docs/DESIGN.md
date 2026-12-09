# 系统架构与模块设计（DESIGN）

## 分层架构与有向无环依赖

`welder_bay_match` 由九个职责独立、单向依赖的领域子包组成（严格遵循有向无环图，仅通过各子包 `__init__.py`、`contracts.py` 与 `service.py` 暴露的公开门面衔接）：

1. **`academy_policy_wal`**：SQLite WAL 排期策略账本与检查点持久化。维护 `policy_versions`、`checkpoints`、`batch_commits` 与 `audit_journal` 四张事务表，通过 `BEGIN IMMEDIATE` 实现幂等提交校验、乐观锁 `revision` 校验、策略回滚以及陈旧/撤回批次冻结。
2. **`exam_slot_intake`**：考位排期批接入与微批切片。校验批号与字段合法性，执行 `[window_start_ms - late_grace_ms, window_end_ms]` 时间窗门禁，拦截未来时间戳穿越与过期迟到票据，并提供微批尾包填充与多中心分片分组。
3. **`booth_pad_norm`**：工位容量与试件厚度归一、填充零掩码与哨兵隔离。屏蔽 `is_padding=True` 填充槽位对均值、中心冷启收缩与有效权重的任何影响；过滤非有限数值与 `-999` 类哨兵；采用有序最小锚点平移计算中心矩并施加 `min_scale_floor` 保护。
4. **`center_decimal_red`**：跨实训中心分片 `Decimal` 精确归约。在 `prec=50` 十进制上下文下按 `(center_id, booth_code, coupon_grade, slot_id)` 规范键归约梯度和与损失和，校验跨分片版本一致性与键唯一性，确保任意分片切分或乱序重组结果严格一致。
5. **`schedule_grad_step`**：工位分配排序梯度步进与裁剪调度。对有效样本为空的全填充批执行空操作，应用十进制 L2 范数梯度裁剪及版本化衰减学习率，输出规范化十进制权重向量与候选工位排序分。
6. **`safety_quota_gate`**：安全配额、超时隔离与提交门控。区分超时与考官硬超载（硬隔离）和高负荷/厚板试件长尾候选（降权保留）；在提交前校验 `policy_version`、`base_revision`、冻结集合及对拍完整性，不满足条件时拦截写入。
7. **`exam_audit_diff`**：端到端排期编排与前后对账流水。串联上游六大子包执行批次处理、微批/整批一致校验、权重变化量记录以及回滚冻结审计日志输出。
8. **`booth_bench_suite`**：五态重排等价验证器与线性基准套件。对拍逐条、微批、整批、乱序与分片五种模式，并通过 `tracemalloc` 校验线性内存与批延时特征。
9. **`policy_trial`**：新规试算、自适应启用决策与切换退回编排。`PolicyTrialRunner` 复用上游六大引擎对候选 `PolicyRuleSnapshot` 做**账本只读**的全量试算，输出带 1-based 名次、有效权重与分类状态的完整工位榜、票据对账以及含**名次序列**的五态 parity；其单条模式采用流式 Decimal 折叠，避免千票规模下保留上千个分片状态。`TrialWindowController` 以注入时钟维护观测计数，在「厚板证据齐套（`heavy_coverage_met`）」「试算截止（`trial_deadline`）」「临时加场截止（`ad_hoc_deadline`）」「加场信号（`ad_hoc_session`）」之间由系统决定启用时刻，决策幂等。`PolicySwitchOrchestrator` 先跑隔离试算，再经协调器级 `RLock` 屏障串行完成 `publish_policy` 与 `ticket_returns` 落账（新增 `ticket_returns` 表与 `TICKETS_RETURNED` 审计），把切换时窗口已关闭的旧票退回考点，未过期旧票并入新规票池重排；试算投影权重绝不写回检查点。

## 并发隔离与切换屏障

- `AcademyPolicyStore` 的唯一 SQLite 连接（`check_same_thread=False`，供多线程 HTTP 服务共享）由可重入锁 `_lock` 串行化所有公共方法与显式 `BEGIN IMMEDIATE` 事务，杜绝多线程交错导致的 `cannot start a transaction within a transaction`。
- `WelderBayMatchCoordinator` 另有 `op_lock`（`RLock`）把整批「读快照→计算→门控→提交」与策略发布/回滚/切换包成临界区：切换前已开始的批次在旧版本下完整提交，切换后开始的批次必然读到新 revision；显式传入陈旧版本/修订号的请求仍由提交门控以 `409` 拦截。
- 并发试算只持有无状态引擎与局部对象，不经过任何写事务；HTTP `/policies/trial` 与 `PolicyTrialRunner` 可被任意多线程同时调用，正式账本的 revision、权重与批次数在试算前后保持不变。

## 跨模块版本传播与回滚冻结链路

- `academy_policy_wal` 发布或回滚策略时生成单调递增的全局 `revision`，并锁定当前激活的 `PolicyRuleSnapshot`。
- `booth_pad_norm`、`center_decimal_red` 与 `schedule_grad_step` 均绑定同一策略快照下的尺度、衰减与裁剪参数进行计算，禁止混用跨版本分片。
- `safety_quota_gate` 与 `exam_audit_diff` 在提交前同时核验请求声明版本、修订号与冻结批次集合；一旦发生回滚或撤回，被取代版本的在途批次及指定批号立即进入 `FROZEN` 状态，后续重放均被阻断且不修改检查点权重。

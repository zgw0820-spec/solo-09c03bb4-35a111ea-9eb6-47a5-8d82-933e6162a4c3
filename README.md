# 两印刷工位窄带链路 · 套印偏差联合训练试跑平台

两个印刷工位（A / B）在窄带链路上联合训练一个**套印偏差（registration offset, `dx/dy`，单位 µm）预测模型**。
平台用 **FastAPI** 提供试跑接口，两个 **CPU 工作器**各自用 **NumPy** 从内置样本计算梯度；
梯度按调用方给定的**字节上限**打包成稀疏报文（坐标编号计入字节），没发完的余量结转下一步；
聚合端收齐同一步两侧报文才更新权重，工作器收到 ACK 后才扣减已送达梯度。

确认阶段采用**流水线**：一侧完成 ACK 扣账后，立即用新权重与扣账后的余量准备下一步报文，
不必等另一侧确认结束（另一侧可能仍在等确认或重发同报文）；但下一步的权重更新必须等
**两侧都确认完本步且两侧下一步报文都收齐**才发生。收齐后的一步内权重、两侧余量、验证损失与
**实发报文字节数**，在相同参数和丢确认设置下与原串行试跑**逐位一致**；确认最终失败时返回
失败工位与步号，提前备好的梯度会被丢弃、不能推动下一步更新。


- 技术栈：Python 3.11 · NumPy 1.26 · FastAPI 0.115 · Uvicorn 0.34 · Docker Compose
- 拓扑（Compose）：`worker-a`（:8001 容器内）、`worker-b`（:8001 容器内，宿主映射 127.0.0.1:8002）、`api`（:8000）
- 零外部数据/外部服务：样本由固定随机种子在代码内生成，所有结果可复现

---

## 1. 先说结论：报文调小，验证损失怎样变化？

调用 `POST /api/sweep`（默认 `steps=24, lr=0.12`，6 档字节上限）的**实测结果**（本机 Python 3.11 + NumPy 1.26，确定性运行）。
流水线模式为默认执行方式；同一参数下它的权重、两侧余量、验证损失和实发字节与下面的原串行结果完全相同
（`scripts/pipeline_checks.py` 用 12 组参数/故障组合逐位核对，差值均为 `0`）。

| 每侧每步字节上限 | 每报文最多坐标数 | 初始验证 MSE | **最终验证 MSE** | A 实发字节合计 | B 实发字节合计 | 末拍余量坐标 A/B |
|---:|---:|---:|---:|---:|---:|---:|
| **14 B** | 1 | 4.18795 | **0.571294** | 336 | 336 | 19 / 21 |
| **20 B** | 2 | 4.18795 | **0.080783** | 480 | 480 | 18 / 20 |
| **26 B** | 3 | 4.18795 | **0.056056** | 624 | 624 | 17 / 19 |
| **38 B** | 5 | 4.18795 | **0.053200** | 912 | 912 | 15 / 17 |
| **68 B** | 10 | 4.18795 | **0.052734** | 1632 | 1632 | 10 / 12 |
| **140 B** | 22（全量） | 4.18795 | **0.053101** | 3072¹ | 3360 | 0 / 0 |

¹ 工位 A 的 `station_b` 指示列在其样本中恒为 0，对应 2 个坐标梯度恒为 0，所以 A 的全量报文只有 20 个条目 = 8 + 20×6 = **128 B/步**；B 为 22 个条目 = 140 B/步。

**解读**

- 存在明显的**压缩拐点**：报文从 140 B（22 坐标）压缩到 26 B（3 坐标，字节量约 −81%）时，24 拍后验证损失仅从 0.0531 升到 0.0561（约 +5.6%）；放到 38–68 B（5–10 坐标）甚至与全量持平（top-k 选择主要梯度，本身有正则效果）。
- 继续压到 20 B（2 坐标）损失升到 0.0808；压到 **14 B（每侧每步只发 1 个坐标）** 时损失恶化到 **0.5713（约全量的 10.8 倍）**，且 24 拍后两侧仍各有 19/21 个坐标的梯度余量积压——每拍覆盖的坐标太少，结转滞后使模型在有限步数内学不充分。
- 学习率与极小 cap 耦合时还可能震荡：例如 `lr=0.30, cap=14` 在 24 步内发散（验证 MSE ≈ 12.3）。默认 `lr=0.12` 在所有 cap 下稳定；试跑时可调 `lr`/`steps` 观察。

---

## 2. 做成的功能

1. **FastAPI 试跑接口**（`app/api_main.py`）
   - `GET /health`：服务与运行模式；
   - `GET /api/config`：默认参数、线格式、模型/样本元信息、协议说明；
   - `POST /api/trial`：单次试跑，默认走**流水线确认**（`pipeline:true` 可显式指定，`false` 复现原串行执行）。
     返回**每步**的实发字节数（含重传）、权重（22 维）、两侧余量、验证损失、报文明细、故障事件，
     以及 `timeline`（该步两侧**确认结束**与**下一步备报完成**的时刻/先后）。
     确认最终失败时返回 `status:"confirmation_failed"`、`failed_side`、`failed_step`，HTTP 状态码 409；
   - `POST /api/compare`：同一配置下“无故障 vs ACK 丢失重发”双跑，并给出逐拍状态奇偶报告；
   - `POST /api/equiv`：同一配置下**原串行引擎 vs 流水线引擎**双跑，逐拍核对权重/余量/损失/实发字节全等；
   - `POST /api/sweep`：字节上限扫描，返回各 cap 的验证损失曲线与汇总（本 README 第 1 节数据即来自它）；
   - `GET /api/selftest`：服务端内置关键流程自检（线格式、梯度有限差分、5 组故障奇偶 + 串行等价、
     流水线等价、慢确认重叠、确认最终失败、扫描方向）；
   - `GET /ui/`：零依赖中文仪表盘（选 cap 扫描、单次试跑、慢确认/丢 ACK、故障对照、SVG 曲线/
     字节柱状图/确认时间线、逐拍表与每步事件顺序）。
2. **两个 NumPy CPU 工作器**（`app/worker_main.py`，Compose 中为 `worker-a`/`worker-b` 两个容器）
   - 各自持有固定种子的 256 条内置印刷样本（11 个工艺特征 → `dx/dy` 两个套印目标，含工位差异工况、工位偏置列与不同噪声）；
   - 用 NumPy 计算线性模型 MSE 解析梯度（已与中心差分核对，相对误差 ~3.6e-10）；
   - 维护 float32 待发梯度队列（余量），按 `|梯度|` 降序、下标升序的确定性 top-k 打包；
   - 提供建 trial / 发报文 / 重发 / ACK 扣账 / 查余量的 HTTP 协议；同一轮不可重复 prepare（返回 409），
     重复发送只能走 `resend`（逐字节同一报文）。
3. **窄带报文与字节上限**（`app/core/wire.py`）
   - 二进制线格式：**8 B 头**（版本/工位/步号/条目数/标志）+ 每坐标 **6 B**（`uint16` 坐标编号 2 B + `float32` 梯度值 4 B，小端）；
   - 调用方 `max_bytes` 是**整份报文（含头和坐标编号）的硬上限**；可装 `k = floor((cap-8)/6)` 个完整坐标；
   - 装不下的坐标完整保留在 `pending`，下一步与新梯度**叠加**后再选优发送。
4. **聚合更新 + 确认扣账 + 故障重发 + 流水线备报**（`app/core/engine.py` / `aggregator.py` / `worker.py`）
   - 每步：聚合端收齐同一步 A/B 报文后**只更新一次** `W ← W − lr·(ΔA+ΔB)`；
   - 更新后两侧的 ACK 握手**并行**执行；工作器只在收到匹配 `message_id` 的 ACK 后，按报文内精确的
     float32 值从队列扣减（同值相减归零，不重复扣）。**一侧扣账完成即用 `W_{t+1}` 和扣账后的余量
     prepare 下一步报文并暂存在聚合端**，此时另一侧可以仍在等确认/重发；
   - 下一步更新发生的闸门：**本步 A、B 都确认完成，且下一步 A、B 报文都已收齐**。因此提前备报的梯度
     只是暂存，不会在另一侧未确认时被计入更新；
   - 故障注入 `fault: {side, step, drops, delay_ms}`：链路分别丢弃该侧该步前 `drops` 个 ACK、并模拟
     `delay_ms` 的慢确认；工作器被要求**重发同一存储报文**（`message_id` 与 `wire_hex` 逐字节不变），
     聚合端按 `(step, side, message_id/hash)` 幂等去重，随后 ACK 送达、扣账完成；
   - `drops ≥ 6`（等于 `MAX_ACK_ATTEMPTS`）表示**确认最终失败**：报告带 `failed_side`/`failed_step`，
     当前步的聚合更新（已在确认前完成）保留，但另一侧提前备好的下一步报文被列为
     `discarded_next_prepares`（`applied_to_update:false`）并丢弃，`failure.next_update_applied:false`；
     最终权重等于失败步更新后的权重，不再前进；
   - 因此故障运行与干净运行在每拍结束时的 `W`、两侧 `pending` 余量、验证损失、以及**每拍实发字节**
     **位级一致**（自测断言最大差为 `0.0`、逐拍字节差为 `0`），仅故障侧因重传多出的字节不同；
     慢确认（`delay_ms`）只影响时间线，不改变任何训练状态和字节数。
5. **Docker Compose 一键启动**：同一镜像跑 3 个服务，工作器带 healthcheck，API `depends_on: service_healthy`；
   附 `examples/requests.sh`（10 段可直接试跑的 curl 调用，含慢确认、串行等价、最终失败）和
   `scripts/run_local.sh`（无 Docker 时用本机 Python 起同样的三进程拓扑）。
6. **自测脚本**
   - `scripts/selftest.py`：33 项核心断言 + 11 项在线 API 契约断言，共 **44 项全部通过**；
   - `scripts/pipeline_checks.py`：29 项流水线专项 + 4 项在线 API，共 **33 项全部通过**。

---

## 3. 架构与协议

```
                         Docker Compose 网络 / 本机 127.0.0.1
┌──────────────┐  HTTP JSON (prepare/resend/ack)  ┌──────────────────────────┐
│  worker-a    │ ◄──────────────────────────────► │  api (FastAPI)           │
│  :8001 容器  │   内置样本A(seed101,256)          │  - 编排引擎 engine        │
│  NumPy 梯度  │   pending 余量队列 / outbox       │  - 聚合器 Aggregator(W)  │
└──────────────┘                                   │  - 验证集(seed777,512)   │
┌──────────────┐  HTTP JSON                       │  - /api/trial|compare|   │
│  worker-b    │ ◄──────────────────────────────► │    sweep|selftest /ui    │
│  :8001 容器  │   内置样本B(seed202,256)          │  - 故障策略(丢 ACK)       │
│  NumPy 梯度  │                                   └──────────────────────────┘
└──────────────┘                                                   │ :8000
                                                          浏览器 / curl
```

- 报文的“窄带字节”由 `wire.py` 按二进制格式精确记账；HTTP JSON 仅承载解码后的 `pairs`、`wire_hex`、`sha256` 等（试跑平台对链路的仿真）。
- 运行模式由 `WORKER_MODE` 切换：`http`（Compose 默认，API 经 `WORKER_A_URL/WORKER_B_URL` 调两个工作器容器）与 `local`（API 进程内直接实例化两个 `Worker`，供无 Docker 开发/`/api/selftest` 使用）。
- 步内时序（流水线默认）：

```
W_t ──► 两侧同一报文(已备好) ──► 齐收后 W_{t+1}=W_t−lr(ΔA+ΔB)（一步只更新一次）
                                   │
              ┌────────────────────┴────────────────────┐
              ▼                                          ▼
      A: ACK/扣账（可慢/可丢）                B: ACK/扣账（可慢/可丢）
              │ 完成后立即                     │ 完成后立即
              ▼                                          ▼
      A: prepare(t+1)@W_{t+1}                B: prepare(t+1)@W_{t+1}
      用扣账后的余量                          用扣账后的余量
              └────────────────────┬────────────────────┘
                                   ▼
       下一拍更新闸门：本步 A/B 都确认完 且 下一步 A/B 报文都收齐
```

### 每步响应里的关键字段（`POST /api/trial`）

```jsonc
{
  "trial_id": "trial-…",
  "status": "completed",                 // 或 "confirmation_failed"（HTTP 409）
  "params": {"steps": 16, "lr": 0.12, "caps": {"A": 26, "B": 26}, "pipeline": true, …},
  "execution": {"mode": "pipeline", "concurrent_confirmation": true,
                "early_next_round_prepare": true, "ack_attempt_limit": 6,
                "next_update_gate": "both current-step confirmations complete AND both next-step messages collected"},
  "wire": {"header_bytes": 8, "entry_bytes": 6, "index_bytes": 2, "value_bytes": 4, …},
  "model": {"n_params": 22, "feature_names": […11], "target_names": ["dx_um","dy_um"]},
  "fault": {"side": "A", "step": 3, "drops": 1, "delay_ms": 300},
  "fault_events": [{"type":"ack_lost","side":"A","step":3,"ack_attempt":1,"message_id":"A-t3"}],
  "steps": [
    {
      "step": 0, "round": 1,
      "weights_before": [ /* 22 */ ],
      "weights": [ /* 22，本拍聚合更新后的权重 W_{t+1} */ ],
      "val_loss_before": 4.1879, "val_loss": 3.7612,
      "cap_bytes": {"A": 26, "B": 26},
      "messages": {"A": {"message_id":"A-t0","bytes":26,"entry_count":3,
                         "pairs":[[21, -0.42], …], "wire_hex":"…", "sha256":"…"},
                   "B": { … }},
      "message_bytes":  {"A": 26, "B": 26},   // 唯一报文大小
      "bytes_sent":     {"A": 26, "B": 26},   // 实际交链字节（含重传）
      "retries":        {"A": 0, "B": 0},
      "retransmit_bytes":{"A": 0, "B": 0},
      "ack_dropped":    {"A": false, "B": false},
      "carryover": {
        "A": {"pending_coords": 19, "pending_wire_bytes": 122, "pending_l1": …,
              "pending_max_abs": …, "coordinates": [{"index":3,"value":-0.12}, …]},
        "B": { … }
      },
      "timeline": {
        "events": [{"event":"confirm_end","side":"B","at_ms":5.1},
                   {"event":"next_prepare_end","side":"B","at_ms":5.1},
                   {"event":"confirm_end","side":"A","at_ms":605.1},
                   {"event":"next_prepare_end","side":"A","at_ms":605.1}],
        "event_order": ["confirm_end:B","next_prepare_end:B","confirm_end:A","next_prepare_end:A"],
        "confirm_end_ms": {"A": 605.1, "B": 5.1},
        "next_prepare_end_ms": {"A": 605.1, "B": 5.1},   // 末步为 null
        "confirm_order": ["B","A"],
        "next_prepare_order": ["B","A"],
        "next_prepare_before_other_confirm": {"A": false, "B": true}
      },
      "pipeline_confirmation": true
    }
    /* … 每个 step 一条 … */
  ],
  "initial_val_loss": 4.18795,
  "final": {"weights": [ …22 ], "val_loss": 0.05606, "carryover": {"A":…,"B":…}},
  "totals": {"bytes_sent": {"A": …, "B": …}, "bytes_sent_total": …,
             "message_bytes": {"A":…,"B":…},
             "retransmit_bytes": {"A": …, "B": …}, "retries": {"A":…,"B":…}},
  "pipeline": {"enabled": true, "concurrent_confirmation": true,
               "steps": [{"step":0,"event_order":[…],"confirm_order":["B","A"],
                          "next_prepare_order":[…],
                          "next_prepare_before_other_confirm":{"A":false,"B":true}}, …]},
  // 仅确认最终失败时出现：
  "failed_side": "B", "failed_step": 3,
  "failure": {"side":"B","step":3,"types":"ack_attempts_exhausted","ack_attempts":6,
              "weights_after_current_step":[…], "val_loss_after_current_step":…,
              "next_update_applied": false, "completed_steps": 3, "failures":[…]},
  "discarded_next_prepares": {"A": {"step":4,"message_id":"A-t4","bytes":38,
                                    "sha256":"…","applied_to_update":false}}
}
```

`timeline` 中 `at_ms` 是相对整次试跑起点的墙钟毫秒；`next_prepare_before_other_confirm` 表示该侧
下一步备报是否早于另一侧的确认结束（末步无下一步备报，为 `null`）。串行模式（`pipeline:false`）下
`next_prepare_end_ms` 全为 `null`、事件只有两侧 `confirm_end`。

`POST /api/compare` 在此之外返回 `parity`：`state_identical`、`max_weights_abs_diff`、`max_val_loss_diff`、
`max_carryover_diff`、逐拍 diff、故障运行多传字节。`POST /api/equiv` 返回 `equivalence`：
`state_identical`、四项最大差、`max_step_bytes_sent_diff`、`step_byte_mismatches`、`totals_bytes_sent_diff`。

---

## 4. 快速开始

### 方式一：Docker Compose（交付主路径）

```bash
cd /workspace
docker compose up --build        # 首次构建约 1–3 分钟（拉 python:3.11-slim + 装依赖）
# 等待三个服务健康（compose 会等 worker healthcheck 通过后再启动 api）
```

- 试跑台页面：<http://localhost:8000/ui/>
- 健康检查：`curl http://localhost:8000/health`
- 依次执行全部可试跑请求：`./examples/requests.sh`（或 `BASE_URL=http://localhost:8000 ./examples/requests.sh`）
- 停止：`docker compose down`（调试用的宿主端口映射：worker-a → 127.0.0.1:8001，worker-b → 127.0.0.1:8002）

### 方式二：本机 Python（无 Docker，已在交付环境实测）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # 仅 numpy / fastapi / uvicorn

./scripts/run_local.sh                   # 起 worker-a:8001 worker-b:8002 api:8000
# 另开终端：
python scripts/selftest.py --base-url http://127.0.0.1:8000
python scripts/pipeline_checks.py --base-url http://127.0.0.1:8000
./examples/requests.sh
```

也可以只跑不依赖服务的核心自测：`python scripts/selftest.py` 与 `python scripts/pipeline_checks.py`。

### 直接复制的 API 请求

```bash
# 0) 健康
curl -sS http://localhost:8000/health

# 1) 头条实验：字节上限扫描（body 可省略，用默认 6 档 cap）
curl -sS http://localhost:8000/api/sweep -X POST \
  -H 'Content-Type: application/json' -d '{}'

# 2) 小报文试跑：每侧每步 14B（1 个坐标），12 步
curl -sS http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":12,"lr":0.12,"max_bytes":14}'

# 3) 故障注入：A 侧第 3 步（0 基）第 1 个 ACK 丢失 -> 重发同一报文
curl -sS http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":16,"max_bytes":26,
       "fault":{"side":"A","step":3,"drops":1}}'

# 3b) 指定工位某一步慢确认：A 侧第 3 步丢 1 个 ACK 且确认慢 300ms；
#     B 先完成确认并用新权重+扣账后余量备好下一步，A 仍在等/重发。
#     返回的 step 3 的 timeline 给出两侧确认结束与下一步备报完成的先后。
curl -sS http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":12,"max_bytes":38,
       "fault":{"side":"A","step":3,"drops":1,"delay_ms":300}}'

# 3c) 确认最终失败（drops=6 = 最多 6 次 ACK 尝试全部丢失）：HTTP 409，
#     返回 failed_side / failed_step；提前备好的下一步报文在 discarded_next_prepares 中
curl -sS -i http://localhost:8000/api/trial -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":8,"max_bytes":38,"fault":{"side":"B","step":3,"drops":6}}'

# 3d) 原串行引擎 vs 流水线引擎：逐拍权重/余量/损失/实发字节全等
curl -sS http://localhost:8000/api/equiv -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":16,"max_bytes":38,"fault":{"side":"B","step":4,"drops":2}}'

# 4) 无故障 vs 故障 奇偶对照（state_identical 应为 true，差值为 0）
curl -sS http://localhost:8000/api/compare -X POST \
  -H 'Content-Type: application/json' \
  -d '{"steps":16,"max_bytes":38,
       "fault":{"side":"B","step":4,"drops":1}}'

# 5) 服务端内置自检
curl -sS http://localhost:8000/api/selftest
```

参数约束：`steps ∈ [1,120]`；`lr ∈ [1e-4, 2]`；`max_bytes ∈ [14,4096]`（14 = 8 B 头 + 6 B 一个坐标）；
`fault.step ∈ [0, steps-1]`，`fault.drops ∈ [0,6]`（6 = 全部 6 次 ACK 尝试丢失 → 确认最终失败），
`fault.delay_ms ∈ [0,5000]`；也可用 `caps: {"A":20,"B":68}` 给两侧不同上限。
`pipeline` 默认 `true`，可显式传 `false` 复现原串行执行。非法参数返回 400/422；确认最终失败返回 409。

---

## 5. 实测与自测结果（交付前已核对）

在交付沙箱（Debian 12 / Python 3.11.2 / NumPy 1.26.4 / FastAPI 0.115.6 / Uvicorn 0.34.0）中，
用与 `docker-compose.yml` **完全相同的三个进程命令**（`WORKER_SIDE=A/B` 的 `app.worker_main:app` + `WORKER_MODE=http`
的 `app.api_main:app`）在本机起了 HTTP 拓扑（8001/8002/8000）并完成验证：

- `python scripts/selftest.py --base-url http://127.0.0.1:8000` → **44/44 PASS**：
  - 线格式编解码往返、字节计数（8+6k）、cap→坐标数边界（14/20/140）、top-k 优先级、确定性；
  - 两侧 NumPy 梯度 vs 中心差分相对误差 ~3.6e-10；
  - “ACK 前不扣账 / 错误 message_id 拒绝 / ACK 精确扣 1 个坐标 / 重复 ACK 幂等”；
  - 7 组流水线 vs 原串行等价（3 档 cap 干净运行 + 3 组丢 ACK + 1 组 120ms 慢确认）：
    权重/损失/余量最大差 `0.0`、逐拍实发字节差 `0`、累计字节差 `0`；
  - 慢确认重叠（A 慢 120ms 的 t2：B 先确认并备报，事件顺序
    `confirm_end:B → next_prepare_end:B → confirm_end:A → next_prepare_end:A`）；
  - 确认最终失败（B@t3 丢全部 6 个 ACK）：`failed_side=B`、`failed_step=3`、`next_update_applied=false`，
    另一侧提前备报 `A-t4` 在 `discarded_next_prepares` 中且 `applied_to_update=false`；
  - 6 组 cap×故障位置×丢 ACK 次数（含 `drops=2`）的故障奇偶：`state_identical=true`、权重/损失/余量最大差均为 `0.0`，
    故障侧额外字节恰为 `drops × 唯一报文字节`（如 cap=26、drops=2 → 多传 52 B），另一侧 0；
  - 扫描方向断言（140 B 最终损失 < 14 B）；
  - 在线 API 契约：`/health`、`/api/config`、`/api/sweep`、`/api/trial` 字段完整性与字节恒等式、
    `/api/compare` 奇偶、`/api/equiv` 串行等价比对、慢确认时间线、最终失败 409、`/api/selftest` 全 ok。
- `python scripts/pipeline_checks.py --base-url http://127.0.0.1:8000` → **33/33 PASS**：
  - 12 组参数/故障组合的串行 vs 流水线逐位等价（含 README 第 1 节 6 档 cap 的 24 步干净运行）；
  - README 第 1 节整张扫描表的最终损失逐位复现（0.571294 / 0.080783 / 0.056056 / 0.053200 / 0.052734 / 0.053101）；
  - 慢确认时另一侧提前备报的先后（`next_prepare_before_other_confirm`）、事件顺序、末步无下一步备报；
  - 纯时延故障不改变状态、不增加字节；
  - 最终失败的 409 语义与串行结果一致（权重、字节均相同）。
- `./examples/requests.sh` 全 10 段请求退出码 0，JSON 均可解析，对照接口 `"state_identical": true`，
  `/api/equiv` 的 `totals_bytes_sent_diff` 为 `{"A":0,"B":0}`。
- 代表性故障对照（`B@t4, cap=38, drops=1, steps=16`）：
  干净运行 A=608 B、B=608 B；故障运行 A=608 B、B=646 B（恰好多 1 份 38 B 重发）；
  两种运行最终验证损失均为 `0.06398851278327891`，`max_weights_abs_diff=0.0`、`max_val_loss_diff=0.0`、`max_carryover_diff=0.0`；
  流水线默认执行下数值与上述完全相同。
- 慢确认演示（`steps=12, cap=38, fault={A, t3, drops=1, delay_ms=300}`，本机 HTTP 拓扑实测）：
  t3 确认结束 A=605.1 ms / B=5.1 ms，下一步备报完成 A=605.1 ms / B=5.1 ms，
  `event_order = [confirm_end:B, next_prepare_end:B, confirm_end:A, next_prepare_end:A]`，
  即 **B 在 A 仍等待慢确认时已完成扣账并备好下一步**；最终验证损失 `0.07780869568594082`，
  实发字节 A=494（含 38 B 重传）/ B=456，与同参数串行运行逐位一致。
- 仪表盘 `static/index.html` 内联 JS 通过 `node --check`；`docker-compose.yml` 通过 YAML 解析与服务/依赖/健康检查结构核对；
  三个服务进程日志无 traceback/error。

复现实验数字可随时用 `curl .../api/sweep -d '{}'`、`python scripts/selftest.py`、
`python scripts/pipeline_checks.py` 得到（固定种子，确定性；时间线毫秒数为真实墙钟，仅用于观察先后）。

---

## 6. 目录结构

```
/workspace
├── docker-compose.yml        # worker-a / worker-b / api 三服务 + healthcheck + 依赖顺序
├── Dockerfile                # python:3.11-slim + 固定依赖；默认 CMD 跑 api
├── requirements.txt          # numpy==1.26.4 fastapi==0.115.6 uvicorn==0.34.0
├── .dockerignore / .gitignore
├── README.md                 # 本文件（功能 / 实测 / 未完成项）
├── app/
│   ├── api_main.py           # FastAPI 聚合/试跑 API（/api/trial|compare|equiv|sweep|selftest、/ui）
│   ├── worker_main.py        # 工位工作器 FastAPI 服务（WORKER_SIDE=A|B）
│   ├── http_client.py        # API→工作器的标准库 HTTP 对等端
│   └── core/
│       ├── config.py         # 特征/坐标布局、线格式常量、默认参数、固定种子、ACK 上限
│       ├── data.py           # 两工位内置 NumPy 样本 + 独立验证集（固定种子）
│       ├── model.py         # 线性模型、MSE、NumPy 解析梯度、有限差分核对
│       ├── wire.py           # 二进制报文编解码、字节预算打包、top-k 选择、余量描述
│       ├── worker.py          # Worker：pending 队列、prepare/resend/ack 扣账、防重复 prepare
│       ├── aggregator.py     # 聚合器：幂等收件、齐收才更新一次、验证损失、并发安全
│       ├── engine.py        # 串行/流水线轮次状态机、并行 ACK/重发、慢确认、最终失败、轨迹与比对
│       └── peers.py          # 进程内 LocalPeer（local 模式 / 自检）
├── scripts/
│   ├── selftest.py           # 44 项关键流程自测（可 --base-url 校验在线 API）
│   ├── pipeline_checks.py    # 33 项流水线专项自测（串行等价/慢确认/最终失败，可 --base-url）
│   └── run_local.sh          # 无 Docker 起同样的三进程拓扑
├── examples/
│   └── requests.sh            # 10 段可直接试跑的 curl 请求（含中文输出分段）
└── static/
    └── index.html            # 零依赖中文试跑仪表盘（原生 JS + 内联 SVG）
```

---

## 7. 设计取舍、已知限制与未完成项

**有意的建模取舍**

- 链路是**协议级仿真**：数据面（报文送达）可靠，故障只发生在 ACK 通道（可配置丢前 N 个确认）；
  字节数按真实二进制线格式精确计算，但没有模拟真实串口/无线电的时延、丢包、比特错误与带宽时序。
- 流水线的“提前备报”由 API 编排进程调度：两侧确认任务跑在各自线程里，慢确认用 `fault.delay_ms`
  **真实 sleep** 模拟，因此时间线（`at_ms`）是真实墙钟、可用于观察先后；演示时请把 `delay_ms`
  设在几十到几百毫秒（最大 5000），避免长步数 × 大时延把一次请求拖慢。
- 提前备好的报文只暂存在聚合端，**不进入下一步更新**，因此“另一侧还在等确认”不会改变任何训练状态；
  这也是流水线能与原串行逐位一致的根本原因。
- 确认最终失败（`drops = MAX_ACK_ATTEMPTS = 6`）时，失败步的聚合更新（在确认之前完成）保留，
  失败步不计入 `steps[]` 轨迹（`completed_steps` 指示已完成步数），提前备报被丢弃；接口返回 409 但
  报告结构完整。当前失败即终止整个试跑，不提供“跳过失败工位继续下一步”的恢复策略。
- 模型为**线性套印偏差模型**（11 特征 × 2 目标 = 22 坐标），样本是“工艺变量→套印偏差”的合成物理化数据，
  用于验证协议与压缩-损失关系；不是真实工厂数据，数字（如 MSE 0.05）只反映该合成场景。
- 每轮每侧**恰好一份**报文；选择策略为确定性 top-`k`（按积压梯度绝对值），不使用随机稀疏化，保证故障对照与跨运行可复现。
- 聚合规则为 `W ← W − lr·(ΔA+ΔB)`（两侧各 256 条等样本量本地均值梯度；等价于 pooled 均值梯度乘 2，故默认 lr 取 0.12）。
  若希望严格联邦平均，可在 `aggregator.apply_if_complete` 把 `delta` 除以 2。
- 梯度/队列在线格式层使用 float32（值 4 B），权重与损失计算用 float64；ACK 扣账按编码值精确归零。
- 试跑为**同步内存态**：一次 HTTP 请求内跑完所有步骤并返回完整轨迹；worker 的 trial 状态按 `trial_id` 保留在进程内存（无持久化、无鉴权、无任务队列），适合试跑/演示。
  同一 `trial_id` 在一次请求内不复用，因此“每轮只能 prepare 一次”的约束不会影响重跑。

**本环境未完成 / 未能在此沙箱执行的事项**

- 交付沙箱内**没有 Docker 可执行文件与 daemon**（`docker` 不存在、无 `/var/run/docker.sock`、无 root 装包权限），
  因此**没有实际执行 `docker compose build/up`**；Compose 文件仅通过 YAML 结构校验，Dockerfile 为标准 `python:3.11-slim`
  且依赖版本已在本机用与镜像相同的版本安装并完整运行验证。在有 Docker 的环境按第 4 节命令即可启动；
  如构建遇到基础镜像拉取问题，通常是网络/镜像源问题，可配置 Docker registry mirror。
- 未做跨主机/真实容器网络之外的压测与长稳测试；`/api/sweep`、`/api/compare`、`/api/equiv` 会产生较多内部 HTTP 调用
  （每步 2 侧 prepare + 2 侧 ack，流水线再叠加 2 侧下一步 prepare），单机试跑量级仍在秒级（含 `delay_ms` 的演示除外）。
- 未实现更复杂模型（小 MLP）、真实数据接入、训练过程持久化/历史对比、用户鉴权与异步任务化；这些可在现有 `core` 协议上扩展。

**交付前核对**

- 全部 Python 模块已被实际导入并执行（两个 worker 服务、http/local 两种 API 模式、三个自测脚本）；
- `scripts/selftest.py` 44/44 通过、`scripts/pipeline_checks.py` 33/33 通过（均含 `--base-url` 在线契约）；
  `examples/requests.sh` 10 段退出码 0；仪表盘 JS `node --check` 通过；
- 改动文件均位于 `/workspace`（新增项目文件，未改动 git 历史；当前分支 `main`，工作区文件即交付物）。

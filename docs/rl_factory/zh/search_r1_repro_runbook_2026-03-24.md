# RL-Factory Search-R1 复现 Runbook

本文档记录 2026-03-24 这次在 `/data/zyk_data/agentic_rl/RL-Factory` 上复现 RL-Factory Search-R1 的完整排障、代码调整、训练参数理解、smoke test 过程，以及后续在 8x4090 机器上按 `7 卡训练 + 1 卡 RAG` 继续实验的建议。

## 1. 结论摘要

+ 当前这套链路已经完成端到端 smoke test：
  + RAG 服务可正常启动并响应 `/retrieve`
  + MCP `search` 工具可以在开启代理的环境下正常访问本地 RAG
  + 1-step GRPO 训练已跑通
+ 当前最稳妥的资源分配方式是：
  + `GPU 7` 跑 RAG 服务
  + `GPU 0-6` 跑训练
+ 对 4090 来说，原 README 里的 A100 量级配置不能直接照搬。
+ 当前 RAG 默认改成了 `CPU FAISS + GPU 编码器`，优点是能在 4090 上稳定跑，缺点是检索速度明显慢于把索引放到大显存 GPU。

## 2. 今天遇到的主要问题

### 2.1 最开始的 `curl` 不是在打 RAG 服务

最开始的测试命令有三层问题：

+ URL 写错了：`http:127.0.0.1:5003/retrieve` 缺少 `//`
+ Header 写错了：`-H '{Content-Type: application/json}'` 不是合法 Header
+ 当前 shell 存在代理环境变量：
  + `http_proxy=http://127.0.0.1:1082`
  + `https_proxy=http://127.0.0.1:1082`

结果是 `curl` 被代理到 `127.0.0.1:1082`，并没有直接请求 `127.0.0.1:5003`。

正确测试方式：

```bash
curl -sS --noproxy '*' http://127.0.0.1:5003/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["who is the 14th president of niger"],"topk":1,"return_scores":true}'
```

### 2.2 训练里的 MCP 在代理环境下原本也可能失败

训练脚本使用的是 `stdio` 模式 MCP，配置文件是 `envs/configs/mcp_tools.pydata`，其中 `search` 工具会启动 `envs/tools/search.py`。

虽然 `search.py` 原来写了 `proxies={"http": None, "https": None}`，但在当前环境里仍然可能被代理变量干扰。我直接复现过，失败表现是：

+ `requests.exceptions.InvalidSchema: Missing dependencies for SOCKS support.`

因此必须显式禁用 `requests` 对环境变量的继承。

### 2.3 原始 RAG 服务会把 8 张卡都吃掉

原始 `rag_server/retrieval_server.py` 在 `DenseRetriever` 初始化时会执行：

+ `faiss.index_cpu_to_all_gpus(...)`

这会把 FAISS 索引拷到所有可见 GPU 上。你之前看到的现象就是：

+ 单个 RAG 进程占了 8 张 4090
+ 每张卡被占约 5.8GB

这样训练即使只用 4 卡，也会在 vLLM 初始化 KV cache 时失败。

### 2.4 原始训练失败点不是 reward，也不是 MCP，而是 vLLM 初始化显存不足

旧日志 `grpo.log` 的核心报错是：

+ `ValueError: No available memory for the cache blocks.`

这说明当时失败发生在 rollout vLLM 初始化阶段，而不是正式训练阶段。

### 2.5 `nvcc` 不在 PATH 会阻断 RAG 启动

你重新启动 RAG 时遇到：

```bash
rag_server/launch.sh: line 18: nvcc: command not found
```

这是一个无关紧要但会阻断流程的前置检查问题，因此需要改成“有则显示，无则跳过”。

### 2.6 第一次 smoke test 失败是因为 vLLM 参数不满足约束

第一次 1-step smoke test 没有死在 OOM，而是死在：

+ `Enable chunked prefill, max_num_batched_tokens is smaller than max_model_len`

原因是我第一次把 `ROLLOUT_MAX_NUM_BATCHED_TOKENS` 压得过低。将其调回 `4096` 后，第二次 smoke test 跑通。

## 3. 今天做过的代码改动

### 3.1 `envs/tools/search.py`

目标：

+ 让 MCP search 工具在开启代理时仍然稳定访问本地 RAG
+ 修复 `requests` 异常处理里 `response` 为空时报二次异常的问题

核心改动：

+ 使用 `requests.Session()`
+ 设置 `session.trust_env = False`
+ 增加环境变量：
  + `RAG_SERVICE_URL`
  + `RAG_REQUEST_TIMEOUT`
+ 修复 `RequestException` 的 detail 提取逻辑

关键代码位置：

+ `envs/tools/search.py:23`
+ `envs/tools/search.py:38`
+ `envs/tools/search.py:59`

### 3.2 `rag_server/launch.sh`

目标：

+ 默认只占 1 张 GPU，而不是 8 张
+ 没有 `nvcc` 时也能启动
+ 默认对本地地址关闭代理

核心改动：

+ 若未显式指定，则默认 `CUDA_VISIBLE_DEVICES=${RAG_CUDA_VISIBLE_DEVICES:-7}`
+ 默认 `RAG_FAISS_GPU=0`
+ 设置：
  + `NO_PROXY=127.0.0.1,localhost`
  + `no_proxy=127.0.0.1,localhost`
+ `nvcc` 改为可选检查

关键代码位置：

+ `rag_server/launch.sh:11`
+ `rag_server/launch.sh:15`
+ `rag_server/launch.sh:19`
+ `rag_server/launch.sh:31`

### 3.3 `rag_server/retrieval_server.py`

目标：

+ 让 RAG 默认在 4090 上可跑，不再尝试把索引搬到所有 GPU

核心改动：

+ 新增 `_env_flag(...)`
+ `Config(..., faiss_gpu=_env_flag("RAG_FAISS_GPU", False))`
+ `DenseRetriever` 在 CPU/GPU 两种 FAISS 路径下打印不同提示

关键代码位置：

+ `rag_server/retrieval_server.py:19`
+ `rag_server/retrieval_server.py:224`
+ `rag_server/retrieval_server.py:347`

### 3.4 `main_grpo.sh`

目标：

+ 给 4090 提供一套更保守、更容易起步的默认配置
+ 启动训练前先做 RAG 健康检查
+ 默认把训练卡和 RAG 卡分开

核心改动：

+ 默认训练卡：
  + `TRAIN_CUDA_VISIBLE_DEVICES=0,1,2,3`
+ 默认 RAG 健康检查：
  + `curl --noproxy '*' -fsS http://127.0.0.1:5003/docs`
+ 调整为更保守的默认超参：
  + `TRAIN_BATCH_SIZE=16`
  + `MAX_PROMPT_LENGTH=3072`
  + `MAX_RESPONSE_LENGTH=384`
  + `PPO_MINI_BATCH_SIZE=16`
  + `PPO_MICRO_BATCH_SIZE_PER_GPU=4`
  + `LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=8`
  + `REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=8`
  + `ROLLOUT_GPU_MEMORY_UTILIZATION=0.45`
  + `ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096`
  + `ROLLOUT_MAX_NUM_SEQS=256`
  + `TRAINER_N_GPUS_PER_NODE=4`

关键代码位置：

+ `main_grpo.sh:12`
+ `main_grpo.sh:17`
+ `main_grpo.sh:30`
+ `main_grpo.sh:54`

### 3.5 为什么最开始 RAG 会占 8 张卡、每张约 5GB，而现在不会

这是两个改动叠加后的结果，不是单一改动造成的。

#### 原始行为

原始版本同时满足两件事：

+ `rag_server/launch.sh` 没有限制 `CUDA_VISIBLE_DEVICES`
+ `rag_server/retrieval_server.py` 默认 `faiss_gpu=True`

因此 `DenseRetriever` 会执行：

+ `faiss.index_cpu_to_all_gpus(self.index, co=co)`
+ 且 `co.shard = True`

这意味着：

+ 所有可见 GPU 都会被 FAISS 使用
+ 索引会被分片到所有可见 GPU 上
+ 每张 GPU 还会建立自己的 FAISS GPU 资源和临时显存池

在你这台机器上，当 8 张卡都可见时，结果就是：

+ 同一个 RAG 进程会出现在 8 张卡上
+ 每张卡大约占 `5GB-6GB`

这个现象本质上不是 bug，而是“多 GPU 分片索引”的默认行为。

#### 为什么后来这部分显存占用消失了

后来我做了两层收缩：

1. 在 `rag_server/launch.sh` 里默认把 RAG 限制到 `GPU 7`
2. 在 `rag_server/retrieval_server.py` 里默认把 `RAG_FAISS_GPU=0`

第二层是关键。

如果只做第 1 层，不做第 2 层，那么在只暴露 1 张 4090 时，FAISS 会尝试把整个索引搬到这 1 张卡上。我们已经实际验证过，这会直接失败，报出一次约 `64GB` 级别的显存申请：

+ `StandardGpuResources: alloc fail ... size 64559075328 bytes`

所以最终稳定方案不是“把原来的多卡 GPU FAISS 改成单卡 GPU FAISS”，而是：

+ 保留编码模型在 GPU 上
+ 把 FAISS 索引留在 CPU 上

因此现在的显存结构变成：

+ `GPU 7` 只放检索编码模型
+ FAISS 索引在 CPU 内存
+ RAG 进程不再占用 8 张训练卡

这就是为什么你后来看到：

+ 8 张卡上那种“每张 5GB”现象没了
+ RAG 只在 `GPU 7` 上占大约 `1GB`

#### 这里的 tradeoff

原始模式，也就是“多卡 GPU FAISS”：

+ 优点：
  + 检索快
  + 并发能力更强
  + 更适合大吞吐训练
+ 缺点：
  + 会吃掉所有可见 GPU
  + 直接和训练抢显存
  + 在 24GB 4090 上非常不友好

当前模式，也就是“单卡编码器 + CPU FAISS”：

+ 优点：
  + 显存占用低很多
  + RAG 与训练卡可以隔离
  + 在 4090 上稳定，可直接跑通
+ 缺点：
  + 检索明显变慢
  + RAG 更容易成为训练 step time 的瓶颈
  + 如果后续并发更高，CPU 侧检索压力会更明显

换句话说：

+ 原始方案偏“快，但很吃卡”
+ 当前方案偏“稳，但会慢”

对你今天这个目标，优先级应该是先跑通 RL-Factory Search-R1 复现流程，因此当前选择的是更稳的方案。

## 4. 训练参数怎么理解

### 4.1 这几个参数最关键

+ `TRAIN_BATCH_SIZE`
  + 对应 `data.train_batch_size`
  + 这是 prompt 级别的训练 batch
+ `actor_rollout_ref.rollout.n`
  + 每个 prompt 采样多少条 rollout
  + 当前脚本固定为 `2`
+ `PPO_MICRO_BATCH_SIZE_PER_GPU`
  + 每张训练卡一次真正参与 PPO 更新的 micro batch
+ `PPO_MINI_BATCH_SIZE`
  + PPO 更新时使用的 mini batch
+ `ROLLOUT_GPU_MEMORY_UTILIZATION`
  + vLLM 预留给 KV cache 和推理的显存占比
+ `ROLLOUT_MAX_NUM_BATCHED_TOKENS`
  + vLLM 一次 batch 中允许处理的最大 token 数
+ `ROLLOUT_MAX_NUM_SEQS`
  + vLLM 一次 batch 中允许处理的最大序列数

### 4.2 这两个约束需要记住

源码里有两条直接相关的检查：

+ `real_train_batch_size = data.train_batch_size * rollout.n`
+ `real_train_batch_size` 必须能被 `minimal_bsz` 整除

对应代码在：

+ `verl/trainer/ppo/ray_trainer.py:419`

对于当前配置：

+ `tensor_model_parallel_size=1`
+ `context_parallel_size=1`

可以近似理解为：

+ `data.train_batch_size * rollout.n` 必须能被 `trainer.n_gpus_per_node * PPO_MICRO_BATCH_SIZE_PER_GPU` 整除

另外还有一条：

+ `PPO_MINI_BATCH_SIZE % PPO_MICRO_BATCH_SIZE_PER_GPU == 0`

对应代码在：

+ `verl/workers/fsdp_workers.py:201`

### 4.3 为什么 7 卡时 `TRAIN_BATCH_SIZE` 最好取 7 的倍数

如果采用：

+ `TRAINER_N_GPUS_PER_NODE=7`
+ `rollout.n=2`
+ `PPO_MICRO_BATCH_SIZE_PER_GPU=1`

则要求：

+ `TRAIN_BATCH_SIZE * 2` 能被 `7 * 1` 整除

因为 `2` 和 `7` 互质，所以 `TRAIN_BATCH_SIZE` 最稳妥就是取 `7` 的倍数：

+ `7`
+ `14`
+ `21`

## 5. 已验证可复现的 RAG 启动方式

### 5.1 启动命令

```bash
cd /data/zyk_data/agentic_rl/RL-Factory
CUDA_VISIBLE_DEVICES=7 bash rag_server/launch.sh
```

当前默认行为：

+ RAG 编码器跑在 `GPU 7`
+ FAISS 索引保留在 CPU
+ 本地请求默认绕过代理

### 5.2 启动成功的验证命令

```bash
curl -sS --noproxy '*' http://127.0.0.1:5003/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["who is the 14th president of niger"],"topk":1,"return_scores":true}'
```

预期返回：

+ HTTP 200
+ JSON 中包含 `result`

## 6. 已验证可复现的 smoke test 命令

### 6.1 第一次失败的命令

第一次失败不是 OOM，而是 `max_num_batched_tokens` 太小：

```bash
cd /data/zyk_data/agentic_rl/RL-Factory

TRAIN_CUDA_VISIBLE_DEVICES=0,1,2,3 \
TRAIN_BATCH_SIZE=4 \
PPO_MINI_BATCH_SIZE=4 \
PPO_MICRO_BATCH_SIZE_PER_GPU=1 \
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
MAX_PROMPT_LENGTH=2048 \
MAX_RESPONSE_LENGTH=128 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.50 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=2048 \
ROLLOUT_MAX_NUM_SEQS=64 \
bash main_grpo.sh \
  trainer.total_training_steps=1 \
  trainer.total_epochs=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.default_local_dir=/data/zyk_data/agentic_rl/RL-Factory/results/search_r1_smoke \
  trainer.project_name=GRPO_search_smoke \
  trainer.experiment_name=smoke_20260324
```

失败原因：

+ `Enable chunked prefill, max_num_batched_tokens is smaller than max_model_len`

### 6.2 成功跑通的 smoke test 命令

这是今天实际跑通的 1-step 完整命令：

```bash
cd /data/zyk_data/agentic_rl/RL-Factory

TRAIN_CUDA_VISIBLE_DEVICES=0,1,2,3 \
TRAIN_BATCH_SIZE=4 \
PPO_MINI_BATCH_SIZE=4 \
PPO_MICRO_BATCH_SIZE_PER_GPU=1 \
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
MAX_PROMPT_LENGTH=2048 \
MAX_RESPONSE_LENGTH=128 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.50 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096 \
ROLLOUT_MAX_NUM_SEQS=64 \
bash main_grpo.sh \
  trainer.total_training_steps=1 \
  trainer.total_epochs=1 \
  trainer.save_freq=-1 \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.default_local_dir=/data/zyk_data/agentic_rl/RL-Factory/results/search_r1_smoke \
  trainer.project_name=GRPO_search_smoke \
  trainer.experiment_name=smoke_20260324_b
```

### 6.3 成功的判据

本次 smoke test 的关键成功信号如下：

+ 日志中出现 `Training from scratch`
+ 日志中出现 `Training Progress: 100%|...| 1/1`
+ 训练过程中 MCP worker 出现多次：
  + `CallToolRequest`
+ RAG 服务日志中出现多次：
  + `POST /retrieve HTTP/1.1" 200 OK`
+ 主训练进程退出码为 `0`

### 6.4 本次 smoke test 的实际观测

+ 1 step 总时长约 `49.73s`
+ 训练过程中每张训练卡显存大约上升到 `9GB-11GB`
+ RAG 在 `GPU 7` 上稳定占用约 `1GB`
+ RAG 的 CPU FAISS 检索每次大约耗时 `8s-19s`

## 7. 后续 7 张训练卡实验建议

### 7.1 推荐的卡分配

+ `GPU 7` 保留给 RAG
+ `GPU 0,1,2,3,4,5,6` 用于训练

原因：

+ RAG 和训练彻底解耦，避免重新出现“单个 RAG 进程吃掉 8 卡”的问题
+ 训练卡的可用显存更稳定

### 7.2 推荐的 7 卡起步命令

这个配置是“建议起点”，不是今天已完整验证过的配置：

```bash
cd /data/zyk_data/agentic_rl/RL-Factory

TRAIN_CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
TRAINER_N_GPUS_PER_NODE=7 \
TRAIN_BATCH_SIZE=14 \
PPO_MINI_BATCH_SIZE=14 \
PPO_MICRO_BATCH_SIZE_PER_GPU=1 \
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
MAX_PROMPT_LENGTH=2048 \
MAX_RESPONSE_LENGTH=256 \
ROLLOUT_GPU_MEMORY_UTILIZATION=0.50 \
ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096 \
ROLLOUT_MAX_NUM_SEQS=64 \
bash main_grpo.sh
```

### 7.3 为什么建议从这个配置起步

+ `TRAIN_BATCH_SIZE=14`
  + 满足 7 卡下的整除关系
+ `PPO_MICRO_BATCH_SIZE_PER_GPU=1`
  + 先把单卡压力压到最低
+ `MAX_PROMPT_LENGTH=2048`
  + 比默认 `3072` 更稳
+ `MAX_RESPONSE_LENGTH=256`
  + 比 smoke test 的 `128` 更接近真实训练，但还不算激进
+ `ROLLOUT_GPU_MEMORY_UTILIZATION=0.50`
  + 比默认 `0.45` 更适合 rollout 初始化，但还没逼近 4090 极限
+ `ROLLOUT_MAX_NUM_BATCHED_TOKENS=4096`
  + 避免再次触发 chunked prefill 的下界问题

### 7.4 如果 7 卡起步稳定，可以怎么加

建议按下面顺序递增，不要一次改很多项：

1. 先把 `MAX_RESPONSE_LENGTH` 从 `256` 提到 `384`
2. 再把 `TRAIN_BATCH_SIZE` 从 `14` 提到 `21`
3. 再考虑把 `ROLLOUT_MAX_NUM_SEQS` 从 `64` 提到 `128`

### 7.5 如果 7 卡起步仍然不稳

优先按这个顺序回退：

1. `MAX_RESPONSE_LENGTH=128`
2. `TRAIN_BATCH_SIZE=7`
3. `LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1`
4. `REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1`
5. `ROLLOUT_GPU_MEMORY_UTILIZATION=0.45`

## 8. 对速度和资源的现实预期

+ README 里 Search-R1 复现结果基于 `A100 x8`
+ 当前机器是 `RTX 4090 x8`
+ 当前为了稳定性把 RAG 改成了 `CPU FAISS`

因此：

+ 现在“能跑通”不代表“速度接近 README”
+ 当前瓶颈之一已经很明显是 RAG 检索
+ 如果后续追求吞吐，需要进一步优化 RAG，而不是只改训练 batch

## 9. 今天这次复现的最终状态

+ 已修复代理环境导致的本地 MCP/RAG 访问问题
+ 已修复 `nvcc` 缺失导致的 RAG 启动阻断
+ 已修复 RAG 默认吃满 8 卡的问题
+ 已修复 RAG 在 4090 上尝试把 FAISS 索引上 GPU 导致 OOM 的问题
+ 已确认训练不是一启动就 OOM
+ 已完成 1-step 端到端 smoke test
+ 已给出可复现的 RAG 启动命令
+ 已给出可复现的 smoke test 命令
+ 已给出 7 卡训练 + 1 卡 RAG 的推荐起步配置

## 10. 后续建议动作

+ 短期目标：
  + 用第 7 节的 7 卡配置跑 5 到 10 step，确认是否稳定
+ 中期目标：
  + 观察 step time、RAG 检索耗时、训练显存峰值
+ 长期目标：
  + 如果吞吐成为瓶颈，再决定是否尝试更激进的 RAG 部署方式

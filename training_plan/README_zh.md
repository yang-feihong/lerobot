# VLA 训练编排

用户可调配置统一维护在 `training_plan/.env`；镜像、模型的精确哈希
维护在 `training_plan/artifacts.lock`，数据身份由发布物自身的 READY 凭据锁定。入口不读取隐藏的机器默认值，也不依赖
远程工作区的未提交修改。

后续新训练默认仅输入 EE 基准，不输入完整历史指令；前一个控制步 active 时用该 EE 指令，
首帧、inactive/reset 或记录缺失时用当前实测 EE 作为 delta 基准，
`EE_SUPERVISION_SOURCE=recorded_action` 同时为未来监督与 active EE 基准选择
存储的 `action[5:14]`。旧 checkpoint 缺少该字段时仍按历史 `control_action`
解释，不隐式改变监督源。1130 起的旧完整历史模型须显式迁移，不能普通续训或直接推理。

## 专家接管监督

PI05 在现有数据读取、语义采样和损失路径中消费 `meta/action_supervision.json`。
普通示范保持原行为；显式接管数据缺侧车或来源不匹配则报错。源控制归属、物理阶段、
目标完成三者独立，不能把接管结束标成任务完成，也不能把阶段包络当全专家。

专家段尾部不足一个 chunk 仍可监督：Reader 用真实时间偏移保留专家前缀，
`action_supervision_is_pad` 只限制未来目标，不限制真实过去的模型控制历史。
处理器合并现有 padding/EE 双端点有效性，静止尾部补齐不得重新启用接管排除。
模型在 flow 目标、加噪、注意力及各损失/指标上统一隔离无监督尾部；动作归一化统计也
只使用有效专家位置。EE delta 起点必须还有同段内第二个端点。
同一个窗口不跨模型间隔拼接后续专家段；后段由现有 sampler 独立抽取。

接管数据的阶段来自 `stage_boundaries.json/phase_segments` 的精确访问范围；允许模型执行后
专家退回更早阶段，不跨模型区借用阶段或完成状态。`context_frame_ranges` 仅说明事实上下文
可用性，不为模型区赋予阶段。旧包络语义侧车、跨访问的 goal/complete 关系会明确报错。
缺少完成证据的关系以 `completion_source=unobserved` 登记，运行时用 `task_complete_is_pad`
单独屏蔽 complete 的干净目标、加噪、损失和指标，仍保留其他动作监督；类先验不把未知计作负类。

仍使用既有 preset、state×instruction 分组、配方和不可变 release，不新增 DAgger trainer。
当前掩码适配仅支持 map-style PI05；未适配的 streaming/其他 policy 明确拒绝。
普通 resume 仍锁定旧发布版本；采用新数据需显式发布及 fork，不热改运行中的训练。

## 数据配方与不可变发布

任务用 `data_recipe` 选来源组合，用 `training_preset` 选监督矩阵，两者独立。
配方唯一维护在 `data_postprocessing/config/pipeline_sources.json`，训练不另维护目录映射。
每个逻辑配方只有一个 `training/<recipe>` 入口，指向 `release_history/` 中有验收凭据的不可变内容，包括单组件配方。训练解析真实内容路径并锁定；代码更新和监督 preset/权重变化不复制数据。数值、语言或阶段语义确实变化才产生历史内容版本。

```bash
bash training_plan/prepare_dataset.sh --task TASK \
  --datasets-root /data01/yangfeihong/MEM_videos/datasets/b2_z1
```

可用 `--jobs training_plan/某计划.json` 选择维护中的计划。该入口使用数据处理容器，
不需要 GPU、不调用标注模型：展开 preset、登记配方请求、验收全部组件和矩阵覆盖、
用已有 merger 复用视频硬链接，最后原子发布唯一 canonical sidecar、READY 凭据及索引。
缺失/过期组件须回数据流水线 reconcile 或补标注，不允许换路径绕过。
已登记配方在后续标注绑定成功后自动刷新；失败时索引保持 STALE，新训练拒绝使用。
发布后不原地更新。数值、metadata 的内容校验与接收视频的路径/大小检查写入凭据；
这不等于每次启动重新解码/计算所有视频 SHA。

`launch.sh` 按配方和展开后的 preset 自动解析 `training/releases.json` 并复验凭据与矩阵，
仅使用发布物的 `meta/semantic_views.json`。不能手填平行 sidecar 或直接读 cleaned。
原 `dataset_family` 只保留旧配置读取兼容，正式计划统一使用 `data_recipe`。
远程使用前同步相应完整发布目录和生成索引，再走现有 `cluster.sh check/dry-run`；
本地准备不自动传输数据，`cluster.sh prepare` 也不替代本地数据发布。
远程发布解析预检使用已锁定训练镜像中的 Python，以只读挂载保留宿主路径；
不依赖训练节点可能较旧的系统 Python，解析失败仍阻止启动。

普通 resume 从 checkpoint 的 `dataset.root` 锁定原不可变版本，不随索引换数据；
变更配方、监督矩阵或采用新数据必须显式 fork。旧 checkpoint 指向 cleaned 或历史可变
training 目录时不自动迁移，也不修改 checkpoint；应保留历史代码快照续跑或显式 fork。
以下历史实验的路径、专用 sidecar 和数据数目仅为当时记录，不是现行准备步骤。

## 稳定训练/验证划分（recording_hash_v1）

### 第二阶段入口回溯

推门/拉门的 `handle_press` 和外部抓取的 `external_object_grasp` 共用训练采样回溯逻辑。
从物理阶段切换帧向前扫描紧邻、有效的靠近阶段，相对切换帧的底盘 XY 距离首次达到
0.5 m **或**最短 yaw 差首次达到 30° 时，以该帧为采样起点；未达到则取靠近阶段起点。
仅有第二阶段或前段无效/不连续时不回溯，起点同时遵守图像有效前缀和既有时序窗口约束。
回溯帧直接并入该阶段原采样池，不另设比例，不改变任务/组合/域/来源权重。
图像、状态、历史和专家动作均取实际采样时刻；物理边界、完成点、发布数据及录制划分不变。
训练/验证调用同一索引构建逻辑，验证同样包含其 held-out 录制的回溯入口。
`semantic_view_runtime.json` 留存训练采样起点，`validation_sampling.json` 留存验证起点与固定配对。

任务专用 `ENV_FILE` 必须维护在 `training_plan/` 下；集群同步将其纳入内容寻址快照，
start/resume/fork 及对应 dry-run 均显式使用快照中的同一文件，不回落默认 `.env`。
同步训练发布物时可重复传 `sync_training_release.py --reuse-video-root /远程/最小集根目录`，
按接收端 SHA256 校验后复用视频硬链接，仅上传缺失内容，不以大小相同代替内容验收。

### 四类任务联合训练（保留全部单任务、单阶段入口）

新预设 `four_task_balanced` 通过 `task_groups` 引用已有预设，不复制监督矩阵：

| 任务身份 | 引用预设 | 任务占比 | 内部组合数 | 单组合全局占比 |
|---|---|---:|---:|---:|
| `push_door` | `three_stage_plus_full` | 25% | 6 | 1/24 |
| `pull_door` | `pull_joint` | 25% | 3 | 1/12 |
| `bin_grasp` | `grasp` | 25% | 1 | 1/4 |
| `external_grasp` | `external_grasp_joint_plus_full` | 25% | 4 | 1/16 |

采样为任务 → 任务内状态×指令组合 → 仿真/实采 → 可选来源组 → 合法窗口。
任务内沿用原预设的组合权重；默认组合内自动仿真∶实采=3∶1，单域组合使用可用域。
显式域配比仍严格要求覆盖，不会跨任务借数据。修改组的 `weight` 可改变任务占比，
与阶段数、帧数、语言变体数量无关。其实现将每行权重编译为
`task_weight * state_weight / sum(state_weight * instruction_count)`，复用原采样器，
因此 sampler 的 seed/epoch/offset 恢复协议不变；并非逐个 microbatch 强制各任务等量。

在独立 jobs 文件的 job 中选择 `"training_preset": "four_task_balanced"`，
`data_recipe` 指向显式登记的联合配方。配方在数据仓库 `config/pipeline_sources.json`
登记全部 `components`，并用 `component_tasks` 对每个组件 ID 明确赋值为上述任务身份。
准备流程复用原组件合并器和视频硬链接；只给新候选 canonical sidecar 的每个 episode
补充 `task_family`，不改源组件、物理阶段、完成点或语言。任务映射纳入不可变发布身份。
这一步只是代码支持，新增预设不会自动创建联合数据、改写 READY 或启动远程训练。

运行配置保存 `dataset.semantic_task_namespaces` 及展开后的带任务前缀矩阵和权重；
加载时将阶段/指令投影为 `task::name`，仅隔离采样和指标身份，不增加网络输入，
不改写原 canonical sidecar。缺少/未知任务身份、缺少配置组合或训练/验证拆分缺任务均报错。
普通 resume 不得更换任务身份、矩阵或权重；变更需显式 dataset fork。
`semantic_view_runtime.json` 记录实际任务概率及每个采样池权重；训练/验证的语义指标及
物理阶段指标带任务前缀，推门和拉门的同名阶段不会合并统计。联合任务仍继承共享模型默认配置。

所有原有单任务/单阶段 preset、未声明任务命名空间的旧数据和 checkpoint 保持原路径。
复用已验收但没有 `task_family` 的发布物时，可在 job 显式声明
`task_source_groups: {任务身份: [来源组, ...]}`；默认关闭，不从目录或阶段名猜测。
四任务必须全部声明，来源组全局互斥，每个 episode 的全部来源组必须落在同一任务；
未知组、跨任务组和与已有 `task_family` 冲突均拒绝。只有训练加载时在内存中投影，
不改写 canonical sidecar、发布凭据或自然语言；映射写入 checkpoint 并锁定普通 resume。
例如纯实采推门可明确声明 `full_door_episode/independent_handle_press/partially_open_traversal`，
拉门声明 `pull_door_approach/pull_door_handle/pull_door_traversal`。混合数据若两任务共享
`simulation_full_episode` 等来源组，此方式不能消除歧义，必须由发布物明确任务身份。
新建联合配方仍按上述正式数据准备入口声明 `component_tasks`，不为兼容训练重写旧发布物。
全局 batch 不变时，联合训练 100k 的每任务采样预算约为单任务 100k 的四分之一，
步数不因选择联合预设而自动扩大。

### 仿真 / 实采比例（训练配置，不是数据配方）

`five_task_balanced` 在既有组合编译器上增加 `external_placement`（单阶段
`external_object_placement`），五类任务各占 20%；推门引用
`three_stage_plus_full`、拉门引用 `pull_joint_plus_full`，两者内部均为三个物理阶段
各搭配本阶段 goal 与 full command，共六类组合，各占本任务的 1/6。
筐内抓取沿用 `grasp`，外部抓取沿用 `external_grasp_joint_plus_full`（四组合）。
旧 `four_task_balanced` 保持不变。具体训练轮次在本轮任务配置中选择该 preset；
采用新 READY 发布物时必须显式 fork，
保留原模型、optimizer、scheduler 和 EE/MEM 契约，不改写历史 checkpoint。

同一正式发布物可重复用于任意比例，无需重建或复制数据。在 job 中增加
`"domain_weights": {"simulation": 3, "real": 1}` 即为仿真 3:实采 1；
也支持在 `semantic_training_presets.json` 的某个 preset 中设置同名默认值，job 显式值优先。
`{"simulation": 1}` 为仅仿真，`{"real": 1}` 为仅实采；未写的域或权重为 0 的域不参与。
新训练不设置 `domain_weights`（配置中保存为 `null`）时，默认每个状态×指令组合内
仿真∶实采为 **3∶1**；组合内只有仿真或只有实采合法样本时，全部采该来源。
可用域在历史窗口、静止帧等合法性筛选后确定，不依据整个数据集的来源总数。
显式 `{}` 保持历史按合法帧自然混合，不强制域比例；显式数值权重仍严格要求所选域覆盖。
所有数值须有限、非负且总和为正。

采样顺序是：状态×指令组合 → 来源域 → 可选 source_group → 合法帧。
任务可用 `instruction_domain_weights` 显式覆盖某指令的来源域策略，例如
`"domain_weights": {"simulation": 3, "real": 1}` 配合
`"instruction_domain_weights": {"full_episode_command": {"simulation": 1}}`，
表示 full 组合只采仿真，其余组合仍为 3:1。组合等权不变；六组合时整体为 7:1。
覆盖项必须引用已配置指令、非空且不能启用全局排除的域；不自动容忍缺失域。
策略写入 config/runtime，普通 resume 禁止悄悄变更，需显式 fork。
因此默认组合等权不变，3:1 是**每个组合内部**的比例，而非整个数据集 episode 数配额；
小域会重复采样，有限 batch 允许取整误差，不承诺每个 batch 恰好 3:1。
显式权重下，任一启用组合在所需域中无合法帧（包括历史过滤/窗口检查之后）就报错。
只有上述自动默认策略允许单域组合自动使用唯一来源；显式逐指令来源限制不自动放宽。
某个域根本不存在时，不应选择要求该域的混合策略。

数据处理负责保存逐 episode 不可变来源证据：转换 manifest 的 `data_domain=simulation|real`；
历史发布物无需改写：`source_type=accepted_simulation_shard` 是仿真，ROS bag 原始录制后缀
`.bag/.bag.active` 是实采。训练加载时以 episode 编号和原始 `bag_path` 与 sidecar 精确连接并验冲突；
不读取原始挂载、不根据目录名或网页 tag 猜测。现有发布物已具备这些字段，因此没有迁移数据实体的必要。

零权重域在数据加载、hash 划分和动作统计前排除；其余录制保持原 hash 归属，不重洗牌。
训练 complete/布尔 loss 先验使用实际联合采样质量计算。连续动作归一化仍是所选录制/合法关系的
确定性数据统计，不随正权重比率重复物化样本。已有发布物中的 state 等固定归一化统计
保持原发布契约，不因比例切换改写。验证的录制仍来自原 held-out 划分，
但样本由与训练共用的采样器构建逻辑选取，沿用域/来源/阶段/指令及静态、运动优先权重，
不再退回 held-out 自然帧分布。`max_eval_samples` 只控制评估预算；
有限样本按同一最大余数配额法舍入（例如 512 帧、2:3 为 205:307），小池可重复抽样，
重复配对保留其评估质量，不去重或改为截断配额。0 表示同分布的 epoch 大小，而非取消权重。
固定 seed 的验证选择不推进训练采样器或消耗其 RNG；选中的 frame/intent 与组权重写入
`validation_sampling.json`。不同配置的 val loss 对应不同目标分布，不能直接横比。
验证缺少训练所需域或采样组时明确拒绝，不悄悄重分配权重，也不挪动录制的 hash 划分。
运行 `semantic_view_runtime.json` 记录域策略、各组合/域实际权重及合法配对数，checkpoint config 保存策略。
普通 resume 不允许改变域权重，调整比例应显式 fork，保持数据发布身份不变。
旧配置缺少域策略或保存 `{}` 时继续自然混合，不因新默认值变化而改写；普通 resume
沿用已保存策略，新训练/fork 才采用新默认。运行审计中的 `domain_sampling_policy`
明确标记自动 3∶1，`sampling_groups` 保存每个组合/来源实际权重。

这与 `dataset.image_source/mixed_sim_probability` 的图像替换增强完全独立，不能用图像增强概率代替录制来源比例。

多场景推门 Stage2 的 150k→200k 分支续训维护在
`all_push_stage2_resume_jobs.json`：锁定 10908 条正式发布物，使用 `stage2_only`，
仿真∶实采为 3∶1，wholebody6 四卡。用 `fork-dry-run-task` 验收后再用
`fork-task`，显式指定 20261019 的 `checkpoints/150000`；保留模型、优化器和训练状态，
新建输出与 W&B run，旧模型的 reset selector 结构保持不变。

11589 条新版多场景推门 Stage2 的四卡 0→100k 任务维护在
`all_push_stage2_fresh_100k_jobs.json`，锁定 READY artifact `cca3f6e…`，使用 `stage2_only`。
从基座全新初始化，不读取上轮模型、配置或优化器；使用当前共享 full-MEM profile、
默认 physical 工具轴、默认组合内仿真∶实采 3∶1（单域自动适配），历史指令输入关闭。
通过 `TRAINING_JOBS_FILE=training_plan/all_push_stage2_fresh_100k_jobs.json`
选择计划，再执行 `cluster.sh prepare wb6`、`dry-run-task`、`start-task`；
reset 监督放在发布物之外，并仅屏蔽已审计未知目标的分类 loss。

2026-11-08 已停止上述误配的 Stage2 新训。当前推门全流程任务改用
`all_push_joint_plus_full_fresh_100k_jobs.json`，任务
`all_push_joint_plus_full_sim3_real1_fresh_100k`：沿用同一 11589 条 READY 发布物，
`three_stage_plus_full` 的六个状态×指令组合等权，组合内默认仿真∶实采 3∶1，
单域组合自动使用唯一来源。wholebody6 四卡从基座重新训练 0→100k，
不加载已停止的 Stage2 权重/优化器，不启用历史指令输入，新建输出和 W&B run。
旧 Stage2 计划与产物仅保留作历史记录，不能冒充全流程六组合训练。

远程 dry-run 包含正式发布物解析和大数据集的语义前置检查；编排等待上限由
`.env` 的 `CLUSTER_DRY_RUN_TIMEOUT_SECONDS` 配置，默认 300 秒。
超时会输出诊断容器日志后停止，不启动训练，也不会绕过任何数据验收。

训练和开环评估共用 `datasets/episode_split.py`，不保留按任务/数据来源末尾截取的旧算法。
分组单位是不可变的原始录制身份：优先语义 sidecar 的 `recording_id`，否则使用
标注中保留的原始 `source_path`。该路径是采集 provenance，不是当前数据集挂载位置；
搬迁数据不应改写它。同一录制的不同阶段、clean/converted 副本及语义视图必须保留同一身份。
不要用 episode 编号、basename、语言、有效阶段、数据集目录或追加位置代替录制身份。
没有语义侧车的数据必须显式提供 `meta/episode_split_groups.json`：

```json
{"format":"lerobot.episode_split_groups","version":1,
 "recording_ids":{"0":"robot/session/immutable-recording-uuid"}}
```

固定版本命名空间 + 录制身份经 SHA256 得到均匀数，低于 `eval_split` 的整组进入验证。
新增、重排、重编号、合并、筛掉坏阶段、修改语言都不改变已有录制的归属。
不把物体或阶段标签加入身份 hash，避免补标注导致原样本换边。
这避免采集顺序与物体/场景分布系统性关联，给各物体、阶段、批次同样的验证概率；
不声称有限小样本一定精确 90/10。稀有分组需要审查覆盖和比例，不能通过挪动已有样本
或挑选更好看的 seed 强行配额。无训练/验证录制时明确报错，而不是暗中换边。

实际录制身份、episode 映射和两侧列表保存为输出及每个 checkpoint 的 `dataset_split.json`。
普通 resume 校验协议、比例和录制成员，变化必须显式 fork 更新数据集；
老 checkpoint 没有新协议凭据时，不能自动声称其新 hash 验证集是历史 held-out 数据。
历史实验诊断使用其原始代码快照/明确保存的 episode 列表，不新增旧切分算法兼容分支。

## 相机模型槽位

新训练统一将机身 `observation.images.base_0_rgb` 放在腕部相机之前，其余相机按 key
确定性排序，空相机放最后；不继承数据集 JSON 对象的插入顺序。
已有任务 checkpoint 的 resume、继承 schema 的分支训练和推理，均恢复其自身
`pi05_deployment_metadata.json → observation.camera_keys_in_model_order`，因此历史
grasp 的腕部优先顺序仍保留。相机集合变化或 metadata 缺失/重复会报错，不能静默换序。
portable artifact 路径重写保留 JSON key 顺序；模型执行顺序另由显式列表保障。
仅更新代码即可正确加载历史 checkpoint，无需修改原 checkpoint。

## 本轮编排入口

### W&B 本地代理与私有反向隧道

仅在训练机本地保留记录时，在该次任务的环境配置中设置 `WANDB_MODE=offline`，
同时设置 `CLUSTER_WANDB_PROXY_ENABLED=false`。`launch.sh` 显式传递 W&B 模式，
指标保存在远端输出目录的 `wandb/offline-run-*` 中，不自动同步云端。
未配置模式时仍使用 online；直接入口也支持 `--wandb-mode=offline`。

online 模式采用**本地优先、独立进程联网补传**：训练进程只写标准离线 `.wandb` 文件和
`输出目录/wandb_sync/journal.sqlite3` 持久化事件日志，不执行网络初始化或上传。
补传进程使用原生 online SDK，保留同一 run ID，代理恢复后自动补传；初始化超时、断网、
认证失败只影响补传，不会令训练或 checkpoint 恢复退出。队列不因上传失败而删除。
云端 `_step` 是日志事件游标，图表继续使用 `optimizer_step`、`train/step`、`eval/step`，
不能用 `_step` 推断训练步数。活跃队列由训练容器内的独立 CPU 子进程上传，不能由其他
容器直接读写其 SQLite WAL。独立 CPU 补传容器先检查队列外部的原子 `finished.json` 凭据，
不存在时完全不打开 SQLite；凭据与队列的 `finished` 一致后才允许接管积压，不占 GPU。
结束凭据只由训练端在持有 writer 锁时发布，补传进程不补写，避免旧上传会话在 resume 后重新发布过期凭据。
旧队列没有凭据时须先明确确认训练已停止，再手动补传，不用文件锁猜测活跃队列已结束。
直接调用训练脚本时也启动进程内生命周期之外的
子进程补传，但容器整体停止后需要独立补传容器继续运行，或下次 resume 自动读取队列。
可手动补传某个新格式 run：
`python -m lerobot.common.wandb_sync 输出目录/wandb_sync`。
旧 SDK 的归档 `.wandb` 不会自动变成新队列：须显式导入缺失区间，例如
`python -m lerobot.common.wandb_sync --import-native 输出目录/wandb_sync 旧run/run-ID.wandb 34550 42269`。
范围是 `(34550,42269]`，按原 `optimizer_step` 筛选；只导入原始 history 数值和时间，
不回放旧 config、summary、退出标记，也不使用旧内部 `_step` 覆盖新队列游标。
文件必须来自已退出、冻结的旧进程；校验 run ID，并按文件 SHA/记录序号幂等导入。
导入后仍须通过云端 history 核对实际训练/验证步数覆盖，不能仅凭命令退出成功判定补齐。
`last_verified_upload` 仅在结束会话并向云端核对实际 history 游标后写入；本地队列保留作为证据。
恢复和最终核验使用 API 的 `lastHistoryStep`，不使用 summary 的 `_step`：后者可能在最终
评估已写入后仍停留在上一条训练记录，导致错误重放、步数倒退警告和无限补传重试。
运行中的补传器每 60 秒核对实际 history 确认游标，并在队列 metadata 的 `upload_progress`
保存已确认/已提交事件序号；尚有未确认日志且连续 180 秒游标没有前进时，重建 SDK 会话后重试。
这项网络检查只在独立补传进程中进行，不阻塞训练，不删除或改写队列中的事件。
上传会话只根据训练端写入的 `finished` 结束标记调用 `wandb.finish`；独立补传容器中的
文件锁可见性不可靠，不能据此把仍在运行的训练标记为 finished/failed。未正常退出且没有
结束标记的历史队列仍保留并等待明确处理，不由补传器猜测训练已经结束。
同一 run 的队列只允许在同一训练主机内并发访问；迁移机器前应停止旧补传进程，
先补完旧记录或连同队列整体迁移，不能让两台机器同时向同一 run ID 追加日志。
多个训练节点共享模型目录时，CPU 补传服务必须使用
`python -m lerobot.common.wandb_sync --watch-runs 模型根目录 本节点run目录名 ...` 显式限定范围；
禁止每台节点都用 `--watch-root` 扫描共享根目录，以免跨节点接管正在写入的 SQLite WAL 队列。

正式 `start/resume/fork` 在创建训练容器前自动调用 `wandb_proxy.py`，检查本地代理，
建立本地 systemd 用户服务维护的 SSH 反向隧道，并实测远程 W&B API 与对象存储
`storage.googleapis.com`（匿名根路径通常返回 400）；不能只因 API 可达就判定文件上传可用。
网络检查失败只警告，训练继续本地记录；显式 `proxy-up NODE` 仍严格返回探测结果。
`.env` 中 `CLUSTER_WANDB_PROXY_ENABLED=true` 启用，`CLUSTER_WANDB_PROXY_LOCAL_PORT=18000`
是本地 HTTP CONNECT 代理，`CLUSTER_WANDB_PROXY_REMOTE_PORT=18001` 是每台远程的 loopback 监听端口。
容器使用 host 网络并注入大小写 HTTP(S)_PROXY，localhost 绕过代理；HF 仍保持离线。
这不开放公网代理。host 网络下同一节点的 DDP 端口须唯一，现有计划校验负责检查。

隧道独立于提交命令存活，SSH 每 15 秒保活，失联后退出，systemd 每 5 秒重连；
同一节点重复提交复用服务。首次接入会对当前本地用户启用 systemd lingering，使隧道在登出后仍存活；
若系统不允许启用则启动报错，不降级为随会话消失的后台进程。
日志用 `journalctl --user -u lerobot-wandb-proxy-<identity>` 查看，
`proxy-up NODE` 会显示精确服务名，也可独立补建隧道。停止服务用 `systemctl --user stop 服务名`，
但该节点仍有训练时不要停止。服务不依赖当前终端，但依赖本地机器、代理与用户服务管理器；
当前 transient unit 不保证本地重启后自动恢复，重启后执行 `proxy-up NODE`，无需重启已配好代理的训练。

既有无代理的训练进程不能通过修改环境文件热切换。迁移使用：

```bash
TRAINING_JOBS_FILE=training_plan/原计划.json bash training_plan/cluster.sh proxy-resume-task TASK_ID
```

入口先验隧道和完整恢复点，再停止该任务，从最新完整 checkpoint 用原源码快照的
`launch.sh resume` 恢复；配置、优化器、RNG、W&B run 和目标步数沿用，不能换成当前工作区训练实现。
可能丢失最新 checkpoint 后尚未保存的更新（正常小于一个保存周期）。原容器日志归档至远程
`lerobot/logs/`。原快照不能删除；此命令不触碰其他任务。普通新提交依然使用当前工作区内容快照。

### 只复用已训练模型，重新建立训练配置

任务可声明 `model_init_checkpoint`，再用普通 `start-task` 启动：该模式仍由统一入口创建
当前 profile、优化器、scheduler、RNG、数据处理器和 W&B run，只加载源 checkpoint 的
PEFT 模型 tensor；旧训练配置和优化器不加载。起点读取源 `training_step.json`，
`train_steps` 是全局终点，例如 100k 模型到 200k 表示本轮新增 100k 次更新，学习率重新 warmup。
输入/输出语义、基座身份和所有旧 tensor 的名称/形状/恢复值逐项核验；只允许显式新增的
reset selector 保持新初始化，不可静默丢失旧权重。普通 `fork-task` 仍是另一种语义：继承旧配置和优化器。

`dataset_artifact_id` 可显式锁定已发布版本；同一数据支持多种矩阵，训练启动独立检查所选矩阵覆盖，
不修改原发布物、接收凭据或全局发布索引。未显式 pin 时仍要求请求与发布物严格一致。
附加 reset 监督可通过任务的 `reset_preset_sidecar` 放在发布物之外，仍绑定数据 SHA256；
正式生成器 `prepare_reset_presets.sh --output ... --write` 支持此方式，不破坏不可变数据。

本次 Staff1 六组合八卡任务维护在 `staff1_joint_full_fresh_jobs.json`：
`TRAINING_JOBS_FILE=training_plan/staff1_joint_full_fresh_jobs.json bash training_plan/cluster.sh dry-run-task staff1_joint_plus_full_200k`，
验收后使用同计划的 `start-task`。训练输出保存 `model_initialization.json`、
`training_profile_audit.json`、`semantic_view_runtime.json` 和由真实训练 batch 采集的
`semantic_input_audit.json`（自然语言原文、tokenizer prompt、实际 token IDs 及解码结果）。
状态文本格式属于 checkpoint 的预处理契约，独立于连续状态历史输入。
部署和 resume 保留 `policy_preprocessor.json` 的状态 tokenizer 配置；历史空配置 `{}`
按原默认保留 `State: ...`，不能因 `state_action_encoding=continuous` 删除该文本。
训练输入审计同样读取实际恢复的 prompt processor 配置，不根据模型架构推断文本格式；
新格式仍严格拒绝混入旧状态文本，自然语言及状态×指令关系检查始终保留。
新训练（非 resume）显式按配置选择状态文本格式，并随 processor 保存。
热切换比较保存的实际文本格式；文本格式不同则完整重载，不隐式改写旧模型输入。
数据传输用 `sync_training_release.py`，只发送接收凭据列出的训练文件及确实缺失的视频；
发布物中的本地软链接在传输时解引用为内容，远端不保留指向本地挂载的绝对链接。
远端相同视频须 SHA256 一致才硬链接，最终复验所有训练文件及视频内容，不传 raw_nonvisual 或诊断图片。
可用 `--parallel-transfers 16` 分组传输；每个文件只分配一个发送端，连接错峰建立、失败有限重试，
中断文件保留在 `.rsync-partial`，全部发送完成且 SHA256 验收通过后才发布 READY 入口。
已有 VERIFIED 接收凭据时，可用 `sync_training_release.py --expected-video-identities FILE`
传入按发布物相对路径索引的 `{path: {"size": N, "sha256": "..."}}` 子集，复用已验收的
期望哈希以减少本地视频重复预读；未列出的视频仍现场计算。此选项不跳过远端已有视频
或传输后内容的完整 SHA256 校验，任何差异仍拒绝发布。清单来源凭据须随任务证据保留。
代码同步通过校验和及 `--link-dest` 复用同节点已发布快照，仍生成独立的内容身份和文件校验清单。

拉门和外部抓取的四卡 50k 新训练维护在 `pull_external_grasp_50k_jobs.json`，分别引用
`pull_joint`（3×1/3）与 `external_grasp_joint_plus_full`（4×1/4），共用 full-MEM profile。

所有拉门 5122 条的四卡 0→50k 任务维护在 `all_pull_joint_full_50k_jobs.json`，
使用 `pull_joint_plus_full` 六组合等权。full 组合只采仿真，其余组合内仿真∶实采 3∶1；
这是显式任务采样策略，不补造独立单阶段实采的全流程监督。

2026-11-08 的 767 条外部抓取三组四卡对比计划为
`external_grasp_raw_3way_50k_jobs.json`，锁定发布物 `e6554faa…`，
沿用 `external_grasp_joint_plus_full` 四组合等权，全部从基座 0→50k。
三组均设置 `EE_SUPERVISION_SOURCE=recorded_action`、`MODEL_EE_FRAME=physical`、
`GLOBAL_BATCH_SIZE=48`、`HISTORY_PAUSE_MAX_STEPS=0`；每卡 batch=2，四卡累积=6。
每个任务必须使用**独立源码快照中的 `.env`** 固化下表配置，不能只切 TASK_ID 而共用同一环境：

| 任务 | 节点 / GPU | ACTION_HISTORY_ENABLED | EE_DELTA_REFERENCE |
|---|---|---|---|
| `external_raw_nohist_state_delta_50k` | wb2 / 0–3 | false | current_state |
| `external_raw_history_state_delta_50k` | f / 0–3 | true | current_state |
| `external_raw_history_command_delta_50k` | f / 4–7 | true | previous_command |

本轮源码快照与传输、预检、验收记录存于
`MEM_videos/workspace/codex_scratch/external_raw_3way_20261108.rglx38/`。
三份 `src` 内容哈希相同；差异只来自 `.env` 的历史输入开关和 EE delta 基准。
以上为 1108 冻结实验的 legacy 协议：关闭其历史通道时禁止 previous_command；
有历史时取窗口内最近的有效 EE 指令，均不可用时回退到实测 EE。
这不是当前新训练的默认协议：新模式关闭完整历史指令，独立保留单个 EE 基准 token，
严格只取前一控制步 active 指令，否则用实测 EE，不回溯更早指令。

EE 来源由一个配置同时控制动作监督与历史动作输入（包括对应的归一化统计）：
`EE_SUPERVISION_SOURCE=control_action` 选择存储的 `action[16:25]`；
`EE_SUPERVISION_SOURCE=recorded_action`（当前默认）选择存储的 `action[5:14]`。

已有 checkpoint 切换 EE 监督来源必须使用显式 `fork-task`，设置
`EE_SUPERVISION_SOURCE` 后会通过新 run、更新数据及更新训练目标三个条件验收，
继承模型/优化器/scheduler/RNG与累计步数，但重新统计新来源的动作归一化。
张量布局、工具轴、delta 基准和历史窗口不得同时改变；普通 resume 保持 checkpoint 来源，
不会被当前环境变量覆盖。禁止仅换 run 名而继续使用旧监督来源。
直接训练脚本对应 `--ee-supervision-source=recorded_action`，Python/CLI policy 配置对应
`--policy.ee_supervision_source=recorded_action`。它只切换 EE 的 9 个通道，
不改底盘、机械臂模式、夹爪或其他监督，也不自动开启历史输入。
`recorded_action` 指数据集已有列，并不保证每个来源都是 IK 前的 VR 请求；
已核对当前门/抓取仿真生产者：两段列均写入下发关节目标的 FK 结果，
不是两套独立的 IK 前/后目标；后处理可能仅改变控制列，使数值不同但不改变来源身份。
因此该开关不等于已统一实采与仿真的 IK 前原始指令语义。
历史 EE 的 inactive/reset 屏蔽规则仍保留；语义 hold 对两套 EE 列分别保持，不跨来源替换。
部署 metadata/config 保存来源；动作差分与精确动作统计均使用所选来源，
不同来源的统计不可混用。普通 resume 继承 checkpoint，不切换该语义。
部署的历史输入也应提供与所选来源对应的目标；不能将上游请求和下游控制目标视为等价。

精确动作统计仅由主进程执行。该 CPU 预处理使用独立的 Gloo 同步组（最长 6 小时），
不让其他 rank 在训练 NCCL barrier 中空等并触发 watchdog；训练 collective 原有超时保持不变。
主进程失败会通知其他 rank，不能继续读取不存在的统计文件。日志按 episode 和列级归约进度输出。
每批列值独立连续存储，归约逐列合并并释放分块；只有一列归约副本驻留，精确分位数在该独立
副本上原地分区，不同时保存全部列的归约副本。保留原标量分位数插值及 mean/std 算法，
不改变统计样本、数值结果、训练默认值或普通 resume 的统计一致性检查。
新增的预处理运行模块已显式纳入源码快照清单（不依赖本地未跟踪文件），远程 dry-run
还会先导入实际快照中的训练模块，避免本地测试通过而部署漏文件后才在模型加载末尾失败。
新训练若已完整完成统计、但在后续初始化失败，可在 job 中显式配置绝对路径
`initialization_stats_path`（直调入口为 `--initialization-stats-path`）。统计文件旁须保留当次
原始启动配置 `initialization_config.json`；不可变发布身份、划分 seed、任务来源映射、采样配置、
监督 schema 和数值完整性全部一致才复用。它不恢复模型、优化器、步数或 W&B run；
普通 checkpoint resume 仍只使用自己的统计，不依赖该初始化缓存路径。
PI0.5 处理器从基座包加载时，已声明的 tokenizer artifact 默认覆盖包内的旧机器绝对路径，
通过同一 artifact registry 解析；显式 tokenizer override 保留，不改写只读基座文件。

固定基准 EE delta 的新默认协议见下文“EE 基准输入协议（2026-12-09）”。
`EE_DELTA_REFERENCE=previous_command` 保留字段名，但新协议只读取前一个控制步的
active EE，否则使用当前状态；不搜索更早命令，不构造 inactive 历史 token。
`ACTION_HISTORY_FEATURE_NAMES`/`MAX_ACTION_HISTORY_DIM` 保留原投影布局，
EE 之外全部归一化后置零。旧 1106/1108 才使用完整多帧历史兼容路径，
其 `legacy_control_v0`/`active_only_v1` 等字段按原 checkpoint 解释。
SYNC 按同一基准解码；RTC 将旧前缀绝对目标重表达为本次基准下的 delta。
数据、任务/complete 监督、EE 监督源和工具轴均不因输入迁移改变。

新训练默认 `state_history_augmentation=true`：状态独立随机采样并随机保留最近连续 1～13 帧，
当前状态永远保留。默认标称间隔 0.04 秒，每窗间隔偏差标准差为 0.01 秒，
逐间隔抖动标准差为 0.005 秒，间隔范围 0.02～0.08 秒，按数据 FPS 量化。
时间编码使用实际抽样秒数，不再将随机间隔伪装成固定间隔；loss 验证使用同一采样配置，部署使用标称固定间隔。
这不会改变基准指令或未来动作监督。默认暂停增强仍为 0；固定时钟暂停增强不能与随机状态时钟同时开启。
已有训练切换该增强时，显式使用 `--resume-checkpoint=... --state-history-augmentation=true`。
不新建 run、不修改原 checkpoint，继续恢复模型/optimizer/scheduler/RNG、原步数及 W&B run；
该参数只放行状态历史训练增强描述的变化，其余部署契约仍严格校验。普通 resume 不传此参数则继承原配置。
`IMAGE_FRAME_MASK_PROBABILITY` 默认 `0`（完全关闭），范围 `[0,1]`。
训练中每个样本、每个有效图像历史时刻，以该概率均匀选择一路有效相机，
把整张图替换为逐像素独立均匀噪声（原始 RGB 等价范围 `[0,1]`）。
例如 `0.2` 表示约 20% 的有效双相机时刻丢失一路，每路边际约 10%，不是各路分别 20%。
同一时刻最多替换一路；仅有一路有效相机时不替换，缺失相机与历史 padding 不动。
覆盖单帧和 MEM 多帧输入，不修改 attention mask、状态、历史指令或动作监督。
训练与 loss 验证都按相同配置启用；部署关闭。`0` 不消耗随机数，普通 resume 继承 checkpoint 配置。
直接训练入口对应 `--image-frame-mask-probability=0.2`，底层配置为
`--policy.image_frame_mask_probability=0.2`，随 `config.json` / `train_config.json` 保存。

`HISTORY_PAUSE_MAX_STEPS` 默认 `0`，完全关闭暂停增强；正整数要求开启历史动作输入。
训练每个样本均匀抽取 `0..最大值` 个历史步（每步默认 40ms，设为 5 即最多 0.2s），
将短期状态与指令历史一起向更早槽位移动，截掉溢出历史，末端补理想保持。
状态重复当前快照（含原字段值，不模拟物理停稳）；指令底盘零速、机械臂 inactive、reset=0，
夹爪保持最后历史目标，EE 与 reset 目标组按保持模式屏蔽。padding 跟随来源，不把未知命令变成已知。
图像、当前状态/anchor、未来动作及全部输出监督不变。超过窗口的移动使历史全部保持；
loss 验证应用同一配置，部署不执行增强；普通 resume 继承 checkpoint 配置。此增强不模拟接触/回弹动力学。
模型保存输入字段、容量、投影和独立归一化统计，部署按该契约选择实际执行记录；
缺字段报错，缺少启动历史则 padding/mask，不以实际状态冒充动作。
历史字段或容量变化须重建模型，不能热切换相同形状但不同含义的历史输入。
仅复用旧模型权重的新训练可以新增历史投影，保留原权重、新投影单独初始化；
已有历史模型禁止静默换字段语义。关闭开关时不新增投影、不改变旧部署 metadata/schema。

筐内抓取四卡 50k→100k 的权重复用任务维护在 `bin_grasp_fresh_50k_to_100k_jobs.json`，
使用 `grasp`（1×1）与共享 full-MEM profile，在 wholebody2 运行。
数据锁定逻辑入口 `training/bin_grasp_all_real` 当次的 READY 发布物；任务中的配方标识
与该发布物接收凭据一致，不按目录后缀推测内容。用 `start-task bin_grasp_full_mem_50k_to_100k`
进入：仅加载 20261022 抓取模型的 50k 权重，从全局 50k 开始，100k 为终点；
配置、优化器、scheduler、RNG、W&B run 和输出目录全部新建，不用普通 `resume-task` 继承旧配置。
任务固定数据 artifact 而非可重命名的发布入口；拉门仅对审计侧车列明的未知 reset 目标
屏蔽分类 loss，保留原动作与 complete 监督。

`TRAINING_JOBS_FILE` 可选择本目录维护的 `object_grasp_training_jobs.json`、
`object_grasp_camera_fixed_jobs.json` 或
`all_scenes_simulation_fork_jobs.json`，支持 `staff3_grasp`、`all_scenes_simulation` 数据源
。正式任务共用唯一 `training_profile.json`，当前为 full MEM；任务文件禁止覆盖运行模式。
`resume-task` / `resume-dry-run-task` 可额外传明确的
checkpoint 路径；`run_dir_name` 固定原 run，避免误选最新同名任务。
历史任务语义或 artifact 身份的接纳必须显式设置对应 `allow_resume_*_adoption`，
仍校验动作、状态和记忆协议。`sync_full_checkpoint.sh` 与
`sync_full_checkpoint_chunks.sh` 用于包括 optimizer/RNG 的完整恢复点传输并校验哈希。
仅拉取模型与配套 metadata 使用 `sync_eval_checkpoint.sh`，支持
`SYNC_PARALLEL_PARTS`；并行连接错峰建立，SSH 传输失败重试最多五次，
任一分片最终失败或 SHA256 不一致均拒绝报告同步成功，保留远程原模型。
同一 run 追加指令列须显式设置任务字段 `allow_resume_instruction_extension=true`：
状态集合不变、原有每条关系不变，只能追加新指令；不允许删除或改写旧关系，也不放宽
MEM、动作表示、输出结构和 artifact 身份校验。入口仍显式启用 updated-dataset 和
updated-training-objective，重新计算采样先验与动作统计，并保存新语义侧车。

## 可迁移 checkpoint 基座

新 checkpoint 通过 `pretrained_model/base_artifacts.json` 记录基础 policy、MEM-ViT 和
tokenizer 的逻辑 ID 与 SHA256，不把训练机器的绝对路径当作模型身份。各训练节点用
`training_plan/base_artifact_registry.json` 把这些 ID 映射到本机 `/data` 路径；拉到
本地部署时则使用部署目录自己的 registry。加载前会校验实际文件内容，路径不同可以
正常运行，内容不一致会明确失败。

直接调用 `train_vla_pi05.sh` 新训或恢复时，也会自动使用该仓库的
`training_plan/base_artifact_registry.json`，无需手工导出环境变量。
`LEROBOT_ARTIFACT_REGISTRY` 仅用于显式选择其他机器的索引，指定无效路径时不会静默回退。
恢复入口在创建数据集之前检查 checkpoint 所需基座的登记、文件路径和完整 SHA256，
缺失或内容不一致立即失败；模型加载时的身份校验也继续保留。
历史 `directory_tree` 身份覆盖目录内全部文件（包括隐藏文件与下载缓存）；
迁移这类已锁定基座时不能自行排除子目录再沿用原 SHA256，也不能为恢复而修改 checkpoint 哈希。

MEM-ViT 使用 LoRA 或 frozen 模式时，新 checkpoint 不再重复保存冻结的 MEM 基座权重；
真正 full fine-tune MEM-ViT 时仍会保存已训练权重，避免丢失更新。没有
`base_artifacts.json` 的历史 checkpoint 继续使用原有嵌入权重/路径逻辑。

## 训练语义与单次任务配置

两种配置具有不同的生命周期，因此分开维护：

- `training_plan/semantic_training_presets.json` 是长期维护的快捷模板库，只定义可复用的
  `state_weights` 和完整 `state_instruction_matrix`；
- `training_plan/training_jobs.json` 是本轮训练任务配置，选择数据集、记忆模式和训练语义；
- `training_plan/.env` 保存本轮任务共享的步数、batch、模型路径等运行参数。

模板库目前提供 `grasp`、`stage1_only`、`stage2_only`、`stage3_only`、
`three_stage_joint`、`three_goal_conditioned`、`three_goal_plus_full`、`external_grasp_goal_plus_full`，以及拉门专用的
`pull_stage1`、`pull_stage2`、`pull_stage3`、`pull_joint`。
每个快捷项自身包含完整矩阵。

后续正式训练统一按以下分层配置，由 `cluster.sh → launch.sh → train_vla_pi05.sh`
执行：可复用的训练语义放在 preset，任务 JSON 引用 `training_preset` 并选择数据源、
MEM、训练步数、机器/GPU；共享参数在 `.env`，模型/镜像身份在 `artifacts.lock`，数据身份在发布凭据。
新训练组织方式优先新增或复用 preset，不在任务文件中重复矩阵或手工拼接训练命令。
内联矩阵保留为兼容能力，与 preset 使用同一解析和验收链路。

`grasp` 定义 `object_grasp × object_grasp` 的 1×1 矩阵，使用 demonstrated 专家动作和
`goal_end` 完成点；两份正式 grasp 任务均引用 `"training_preset": "grasp"`。
数据来源 Staff3 和 GPU 分配属于任务配置，不写入 preset。grasp 与开门使用同一
`training_profile.json`：图像历史 1–6 帧；连续状态历史上限 13 帧，训练时逐样本随机保留
1–13 帧有效后缀（始终保留当前帧、不越过真实 padding），loss 验证使用同一配置，部署使用全部可用历史。
loss 验证仍保持模型 `eval()` 与 `no_grad()`，不启用 dropout、不更新参数；
只有输入构造复用训练策略，推理 API 的默认输入与部署行为不变。
语言随机化同样遵循 `random_task_variant` / `random_semantic_view`；旧序列化字段
`eval_task_variant` 仅为加载历史配置而保留，不再单独改变验证策略。
此修复仅影响使用新版源码启动的任务，不会修改或重载运行中的冻结源码训练。
禁止任务级 `memory_mode`。
旧 grasp 的 image-MEM checkpoint 保持历史身份，不能无条件 resume 成 full MEM。
实际模型创建并应用 PEFT 后、任何 optimizer update 前，统一入口核验全部模型配置、
共享训练参数、数据处理配置和 adapter 参数名/形状指纹；只有任务语义、数据身份及
数据相关标签比例等显式列出的差异可以保留。失败直接退出，不会继续训练。
输出及 checkpoint 的 `training_profile_audit.json` 保存核验结果。
未来 grasp 与开门混合训练同样通过数据/sidecar 和 preset/任务配置组织；需先准备兼容的
混合数据和采样语义，本次不新增该混合方案。

### 拉门配置

| preset | 物理阶段 × 指令 | 用途 |
|---|---|---|
| `pull_stage1` | `approach × goal_approach` | 接近门 |
| `pull_stage2` | `handle_press × goal_open` | 操作门把手；`handle_press` 沿用统一三阶段 schema 的阶段键 |
| `pull_stage3` | `traversal × goal_enter` | 拉门通过 |
| `pull_joint` | 上述三条关系，阶段权重 1:1:1 | 分阶段联合训练，各阶段只用对应指令 |
| `pull_joint_plus_full` | 对应阶段目标 3 条＋全流程 command 列 3 条，共 6 条关系，各占 1/6 | 三阶段联合＋全流程；与推门 `three_stage_plus_full` 相同矩阵 |

前四项均采用 demonstrated 动作和 `goal_end`。`pull_joint_plus_full` 的全流程列在靠近/把手阶段
使用 `future_goal_end`、通过阶段使用 `goal_end`；6 个状态×指令组合等权，不按时长或数据量混合。
任务指定
`"data_recipe": "pull_door"`、`"training_preset": "pull_joint"`（或某个单阶段），
由发布索引自动选择该配方的 READY 训练集，不维护拉门专用路径变量。
矩阵中的阶段/goal 是统一语义键，推/拉方向必须来自拉门自己的同 episode 标注及动作；
不复用推门语言，也不将独立录制的三个阶段拼成伪全流程 episode。

2026-10-21 本地三份独立拉门数据均已完成清洗：`cleaned/pull_door_approach`
保留 319 条、`cleaned/pull_door_handle` 保留 206 条、`cleaned/pull_door_traversal`
保留 102 条。三者均有 v2 `stage_boundaries.json`（含完成点），且
`diagnostics/independent_door_cleaning_audit.json` 状态为 ok；对应原始标注各有
322/295/105 条 ok 记录。`pull_door_handle` 是历史 `complete_pull_door` 的正式名称，
仅表示独立操作门把手录制；`full_episode_pull` 标注 stage 不代表跨越三阶段。
统一 `training/pull_door` 已生成并验收：627 条、556489 帧，三份 cleaned 与统一集均有
`semantic_views.json` 和四档 `task_variants.json`。语言按原始录制路径精确匹配，禁止使用
清洗前的 episode 编号回退；1254 个视频为源数据硬链接，state/action 不变。
正式准备入口为 `data_postprocessing/run_pipeline.sh`（共享验收及不可变发布），
验收结果在统一集 `diagnostics/pull_door_training_audit.json`，四个 preset 及全部完成点均通过。
本次仅准备本地数据，未新增远程任务或启动训练；选择资源后仍须执行
`dry-run-task` 再训练。`pull_joint` 不等同于跨状态目标条件训练。

完整三阶段拉门录制使用后处理预设 `full_pull_door_episode`，与完整推门共享分段、清洗及完成点验收，
标注来自同一个 episode 的三个阶段 goal＋一个拉门全流程 command，每组四档语言。
独立采集的阶段仍使用原来的三个 pull profile，仅具有本阶段 goal，不能加入 full-command 列。
有无效阶段时保留其他有效阶段，但不生成全流程 command；不得拼接三个独立 episode 冒充完整录制。
在网页人工验收并合入新数据后，将它追加到拉门训练组合，再以
`"data_recipe": "pull_door", "training_preset": "pull_joint_plus_full"` 准备训练发布物。
新矩阵必须在全局存在 6 个合法配对；只有旧的独立阶段数据时会明确报缺少全流程样本，
不能伪造指令或静默退化为三组合。这里仅准备支持，不启动训练。

`three_goal_plus_full` 保留 `three_goal_conditioned` 的全部关系，并在三个物理状态中
加入 `full_episode_command`。完整流程语言来自同一 episode 的四档独立标注；在
approach/handle_press 中以 `future_goal_end` 延续到入室完成点，在 traversal 中使用
`goal_end`。默认按允许的状态×指令组合等权采样，四档语言在选中组合内采样。

### 分阶段联合＋全流程（不展开阶段目标的跨状态配对）

`three_stage_plus_full` 在 `three_stage_joint` 的三条对应关系上增加全流程列，共 6 个组合：

| 当前状态 | 对应阶段指令 | 全流程指令 |
|---|---|---|
| `approach` | `goal_approach` | `full_episode_command` |
| `handle_press` | `goal_open` | `full_episode_command` |
| `traversal` | `goal_enter` | `full_episode_command` |

`external_grasp_joint_plus_full` 使用靠近、抓取各自的阶段目标，再增加全流程列，共 4 个组合：

| 当前状态 | 对应阶段指令 | 全流程指令 |
|---|---|---|
| `object_approach` | `object_approach` | `full_episode_approach_grasp` |
| `external_object_grasp` | `external_object_grasp` | `full_episode_approach_grasp` |

每个单元格是一条允许关系：阶段目标模仿专家至本阶段目标完成点；全流程在前面的状态中
延续至全流程完成点（`future_goal_end`），末状态使用 `goal_end`。不加入其他阶段目标的
跨状态配对，也不加入已越过阶段目标的 complete＋hold 配对；选中关系内部到达完成点后的
hold＋complete 仍按统一机制生成。完成点复用已验收的 sidecar，不重新定义完成语义。
默认分别按 6 个组合各 1/6、4 个组合各 1/4 采样，四档语言在组合内采样。
两者走同一训练入口、采样和发布物覆盖检查；选择任务 JSON 中的 `training_preset` 即可。
数据需具备所选关系及全流程语言/完成监督；部分有效阶段和独立阶段仍遵循共享合法窗口规则。
既有 `three_goal_plus_full` 的 12 个组合、`external_grasp_goal_plus_full` 的 6 个组合保持不变。
新增 preset 不自动修改任何既有任务、发布数据或启动训练。

### 所有 preset 共用的采样规则

外部物体抓取使用 `"training_preset": "external_grasp_goal_plus_full"`，
与推门 `three_goal_plus_full` 同一解析/采样/监督链路，定义 2 类状态 × 3 类指令：

| 物理状态 | 靠近物体 `object_approach` | 抓取物体 `external_object_grasp` | 全流程 `full_episode_approach_grasp` |
|---|---|---|---|
| 靠近 `object_approach` | 专家动作，到靠近完成点 | 专家动作，延续至抓取完成点 | 专家动作，延续至全流程完成点 |
| 抓取 `external_object_grasp` | 全段 `complete=1` + hold | 专家动作，到抓取完成点 | 专家动作，到全流程完成点 |

hold 复用现有训练侧确定性保持逻辑：底盘速度为零，保持当前控制 EE 目标和夹爪开度，
不是把绝对位姿或夹爪清零；已完成目标不继续模仿当前正在进行的抓取动作。
状态/指令名称与数据侧抓取标注保持一致；本 preset 不改变原有筐内 `grasp` 1×1 定义。
默认六个状态×指令池各占 1/6，四档语言在选中的池内采样。
该模板不指定数据源/GPU，也不自动创建训练任务。正式训练需先提供通过完成语义审查、
覆盖这六个关系的 semantic views（包括跨阶段 active 和 complete/hold 视图）；
仅有语言标注或 stage_boundaries 不能直接替代。范围内 complete 遵守
`../../data_postprocessing/COMPLETION_SEMANTICS.md`，不以切段事件或阶段末帧伪造完成点。

先选择合法的“物理状态×指令”池，再在池内采样物理帧；sampler 选中的指令会随索引
传到 batch，语言物化不再重新抽另一个指令。默认 N 个组合各占 1/N：
`three_goal_conditioned` 为 9×1/9，`three_stage_joint`/`pull_joint` 为 3×1/3，
`three_goal_plus_full` 为 12×1/12，`external_grasp_goal_plus_full` 为 6×1/6，单阶段与 grasp 为 1×1。不同阶段时长、episode 数、
可用指令数量或语言改写数量，不改变组合的目标概率；每 epoch 配额仅有整数取整差异。
`state_weights` 是组合权重的显式状态系数，默认全为 1；`semantic_source_weights` 如配置，
只调整各组合内部的数据来源比例。某个配置组合在整个训练集中没有合法样本时明确报错，
不虚构标签，也不静默把概率分给其他组合。

不要求整个 episode 或三个 goal 全部有效：保留独立有效的物理阶段和已有语言关系。
独立 Stage2 可加入有依据的 Approach/complete、Open/active，不补造 Enter 完成点。
`stage_boundaries.json` 是物理有效性依据，语言缺失不等于该阶段的观测无效。
只有当前样本实际请求的相机/MEM、state/action 历史及未来动作窗口涉及的物理阶段需要有效；
相邻有效阶段可以跨越，无效间隔不能跨越。随机 MEM 间隔在合法历史范围内采样，
不使用最大可能历史长度一刀切；固定窗口不足的边界样本不进入池。
目标已完成后的 hold 是生成的监督，不再读取无效阶段的未来专家动作。
标签先验按同一组合采样分布计算，归一化统计遍历合法指令配对而非只取第一条指令。

Semantic 训练默认排除“当前指令未 complete，且动作首帧 B2 三维速度精确为 0、
机械臂 inactive”的帧×指令配对。只看首帧，不检查夹爪、reset 或后续是否运动；
complete 依当前指令的完成边界判定，不使用其他阶段的原始 complete 标记。
同一物理帧可保留 Open/complete 而排除 Enter/未完成；没有合法指令的物理帧不会进入
采样池。组合的目标权重保持不变，只在各组合的合法配对中重采样。
验证集不做这项首帧静止过滤，但仍检查物理窗口合法性。
配置保存为 `dataset.semantic_exclude_incomplete_static_starts=true`；启动脚本支持
`--exclude-incomplete-static-starts=false` 以复现旧规则。旧 checkpoint resume 若因此
改变标签比例，仍须显式使用原有“更新数据集”续训入口，不绕过一致性校验。

Staff1 三目标筛选版分支任务维护在 `staff1_goal_filtered_fork_jobs.json`：wholebody6
四卡、full MEM，最初使用 `three_goal_conditioned`，从与 `20261015_180800` 相同的
`20261008_105154_mem_pi05_b2_z1_vla_training_job_staff1_joint_full_mem_arm_mode_complete/checkpoints/050000`
完整恢复点训练到 100000。使用 `TRAINING_JOBS_FILE` 选择该计划，通过
`cluster.sh fork-dry-run-task` / `fork-task staff1_goal_conditioned_filtered_full_mem CHECKPOINT`
执行，建立新 W&B run 和输出目录，保留 optimizer/scheduler，不覆盖历史 run。
筛选开关沿用当前 `DatasetConfig` 的 true 默认值；启动后核对实际保存配置。
2026-10-21 已从统一 `training/staff1/meta/semantic_views.json` 重建专用 goal sidecar，
保留 2284 个有有效阶段的 episode（含 1064 个独立 Stage2）；当时已启动任务的旧划分
为 2055 条训练、229 条验证，九个组合各占 1/9。新任务改用下面的 recording_hash_v1，
不会通过修改本地代码改变已运行的远程快照。
旧的“全部 goal 齐全”侧车会被 preflight 拒绝。远程启动仍必须通过上述统一入口验收。

多场景实采＋仿真的跨阶段耦合任务维护在 `all_scenes_goal_mixed_jobs.json`：
wholebody F 八卡、共享 full MEM，最初使用 `three_goal_conditioned` 从基座初始化训练至 100000，
建立 W&B `5ic4dyp1` 和 `20261022_214058` 输出目录。使用混合集
`all_scenes_plus_simulation_auto_open_v1` 的专用语义侧车；
该侧车由上面的正式构建器从混合集 canonical sidecar 生成，不筛掉独立 Stage2 或部分有效阶段。
采用 `recording_hash_v1` 划分；每卡 batch 2、梯度累积 3，
八卡全局 batch 仍为 48。通过 `TRAINING_JOBS_FILE=training_plan/all_scenes_goal_mixed_jobs.json`
选择任务，再执行 `cluster.sh prepare f`、`dry-run-task all_scenes_goal_mixed_full_mem` 和
`start-task all_scenes_goal_mixed_full_mem`。

2026-10-23，上述两个任务均切到 `three_goal_plus_full`，显式选择
`semantic_views_three_goal_plus_full.json` 和 instruction-extension 许可，从各自最新完整
checkpoint 通过 `resume-task` 继续，原 W&B run、输出目录和 100000 目标不变；
Staff1 原 run 为 `20261021_205355` / W&B `cu9o541l`。
12 种状态×指令组合各占 1/12。两份侧车均从 canonical 重建，分别保留 Staff1 的
2284 条和混合集的 6236 条，不沿用要求全 goal 齐全的旧文件；其中 1088/4654 条分别具有
同 episode 全流程语言及有效 Enter 监督（仿真 2074 条全部覆盖），其余仍保留可用三目标。
全流程四档语言精确绑定原录制，完成点复用同 episode 的入室完成点；不补造独立 Stage2 的
全流程指令。两条任务均采用当前统一采样、时序合法性、静止首帧筛选及 recording hash 划分。

2026-10-24，Staff1 `three_goal_plus_full` 的后续目标调整为 150000，维护在
`staff1_goal_filtered_fork_jobs.json`。等待原任务完成 100000 并保存完整恢复点后，
通过统一 `resume-task` 从该点继续；保留原 W&B run、输出目录、12 组合和四卡资源。

Staff1 三阶段联合的 100k→200k 续训维护在 `staff1_joint_resume_jobs.json`：
wholebody2 四卡、`three_stage_joint`、共享 full MEM，恢复 `20261008_105154` 的完整 100k
checkpoint（模型、optimizer、scheduler、RNG），沿用 W&B `3cmk2ai6` 与原 run 目录。
数据划分和采样使用最新统一代码：`recording_hash_v1`、三个组合各 1/3、合法时序窗口和
未 complete 静止首帧筛选。通过 `TRAINING_JOBS_FILE=training_plan/staff1_joint_resume_jobs.json`
选择任务，用 `resume-dry-run-task` 验收后执行 `resume-task staff1_joint_full_mem CHECKPOINT`；
统一入口显式开启 updated-dataset / updated-training-objective，不使用旧数据顺序的复现语义。
新验证集可能包含前 100k 已训练过的录制，不能声称它是全程未见数据的独立 held-out 集。

新任务指定来源配方与监督 preset：

```json
{
  "data_recipe": "staff1",
  "training_preset": "three_goal_plus_full"
}
```

语言与全流程指令由数据流水线绑定，训练准备只消费验收后的组件，不手动拼标注路径。
仍按独立有效阶段保留关系，不要求每个 episode 三个 goal 齐全；全流程自身的语言和完成
证据必须齐全，不从其他 episode 或 goal_enter 文字补缺。发布器检查 preset 所需的全局组合覆盖。

单次任务支持两种互斥、等价的配置形式。使用快捷配置时，在
`training_jobs.json` 中只引用名称：

```json
{
  "data_recipe": "staff1",
  "training_preset": "stage1_only",
  "resources": {
    "node": "f",
    "gpu_ids": [0, 1, 2, 3],
    "main_process_port": 29500
  }
}
```

任务只读取自动解析发布物的 `meta/semantic_views.json`，不配置 `semantic_views_file`。

不使用快捷配置时，在 `training_jobs.json` 的该任务内直接填写完整权重和矩阵：

```json
{
  "data_recipe": "staff1",
  "resources": {
    "node": "f",
    "gpu_ids": [0, 1, 2, 3],
    "main_process_port": 29500
  },
  "state_weights": {"approach": 1.0},
  "state_instruction_matrix": {
    "approach": {
      "goal_approach": {
        "status": "active",
        "action_supervision": "demonstrated",
        "completion_boundary": "state_end"
      }
    }
  }
}
```

同一任务不得同时写 `training_preset` 和内联矩阵。增加普通训练任务只修改
`training_jobs.json`；只有新增值得长期复用的语义组合时才修改 preset 库。两种形式最终
经过同一个解析、sidecar 校验和训练入口，不存在两套训练语义。

数据侧的全部候选语言视图仍由数据集的 `meta/semantic_views.json` 提供；训练矩阵是
其严格的运行时白名单。运行时直接按照“物理状态 × 规范化语言意图”选择视图，不使用
任何视图分类简称。`launch.sh` 在开始训练前会逐 episode 校验
sidecar；每个已有关系的状态、监督方式和完成点必须匹配，重复监督直接报错。
允许某条 episode 缺少部分关系，只采其合法配对；全局配置组合没有监督则报错。
sidecar 中未被矩阵选择的其他候选
语言不会进入训练。

查看某个任务的完整语义而不启动训练：

```bash
bash training_plan/launch.sh describe staff1_stage1_full_mem
```

当前任务计划直接配置三条关系：`approach × goal_approach`、
`handle_press × goal_open`、`traversal × goal_enter`。即使这些语言视图在不同 episode
的 sidecar 中来自不同历史分类，训练选择也只取决于这里明示的状态—指令关系。

每个任务可在 `training_jobs.json` 里通过 `train_steps` 独立指定训练终点；省略时才使用
`.env` 的共享默认值。入口按任务的 `gpu_ids` 数量自动计算梯度累积，不同 GPU 数量的
任务仍保持相同的全局 batch size。Staff1 统一数据集同时包含完整 Staff1 episode 与
单独采集的 Stage2 episode。

## 一键流程

```bash
# 查看机器、GPU 与本轮6个任务的固定分配
bash training_plan/cluster.sh describe

# 校验镜像、代码快照、数据集、基础模型和 MEM 权重
bash training_plan/cluster.sh prepare all

# 训练运行期间只发布新代码快照，不执行GPU探针或大文件哈希
bash training_plan/cluster.sh sync-code all

# 首次启动本轮6个任务
bash training_plan/cluster.sh dry-run-plan
bash training_plan/cluster.sh start-plan

# 异常中断后，从各任务最新完整 checkpoint 续训
bash training_plan/cluster.sh resume-dry-run-plan
bash training_plan/cluster.sh resume-plan

# 只验收并恢复一个任务；用于不同任务独立到达迁移点的场景。
bash training_plan/cluster.sh resume-dry-run-task TASK_ID
bash training_plan/cluster.sh resume-task TASK_ID

# 前台检查训练进程、日志错误、checkpoint 和磁盘空间
bash training_plan/cluster.sh status
```

`prepare` 会生成带内容哈希的只读版本标识，传输当前工作区内所有已跟踪文件，
以及本目录的正式编排脚本。训练采用“一任务一容器”，前台恢复入口是容器主进程，
统一托管训练 worker 组；
不使用云平台上不生效的 `docker exec`。容器入口会等待训练结束，并在容器停止时
把终止信号转发给完整训练进程组，Docker会保留120秒的优雅退出窗口；普通手工
入口仍保持原有后台启动语义。

`resume-plan` 只接受包含完整 `train_config.json` 和原 W&B `run_id` 的 checkpoint。
续训不创建新 run，而是使用 `wandb resume="must"` 接回原 run。续训校验复用首次
`prepare` 已验证的CUDA环境，不会在其他任务运行期间额外启动GPU探针。

两个 `dry-run` 命令使用一次性、无 GPU 的容器，逐项覆盖本轮全部6个任务。它们复用
正式镜像、挂载点、代码快照、任务映射和入口参数，但不会载入模型或启动训练。
`resume-dry-run-plan` 还会逐项读取真实的最新完整 checkpoint，验证优化器状态、原
W&B `run_id`、`resume="must"` 参数，以及续训时不会被入口默认值改写训练总步数。

普通 resume（包括仅另起 run 名称）在锁定同一 `release_history/<recipe>/<64位内容ID>`
时复用 checkpoint 自带的动作归一化统计，不重新遍历全部动作窗口。复用前仍校验发布路径、
语义文件哈希、录制选择/训练验证拆分、采样条件、EE 安装与工具轴元数据、完整动作 schema、
统计维数/有限值/分位数顺序及计数；不一致即报错。新训练、显式更新数据/监督及历史可变
目录仍重新测量，不能把这个优化用于绕过数据或监督迁移校验。

## CUDA 故障自动恢复

正式前台容器入口（`LEROBOT_TRAIN_FOREGROUND=true`）默认启用进程级恢复，
`TRAIN_CUDA_MAX_NO_PROGRESS_RESTARTS=3`、`TRAIN_CUDA_RETRY_DELAY_SECONDS=60`；设次数为 `0` 关闭。
普通手工后台启动仍保留原语义，不启用这个前台 supervisor。

只有日志明确出现 CUDA illegal instruction、illegal memory access、unspecified launch
failure 或 device-side assert，才允许整组退出后重建全部 worker；不在受损 CUDA 上下文中
重试算子，不保存故障后的内存状态，也不自动换 GPU、改卡数或执行 GPU reset。
OOM、配置/数据错误、普通 NCCL timeout 不在自动恢复白名单中。人工停止、正常完成不重启。
不限制训练全过程的累计重启次数。只有反复停在同一完整 checkpoint、没有持久化进展时，
才使用上述连续无进展重试预算（默认 3 次）；提交更新的完整 checkpoint 后预算重置。
日志步数上涨但尚未保存完整 checkpoint 不算持久化进展；恢复点倒退时停止并保留现场。
旧 worker 组无法清理时拒绝并行启动。
分布式 CLI 的未捕获异常先完整打印 traceback，再由失败 rank 立即以非零码退出，
交给 launcher 终止同组 worker；不进入可能等待其他 rank 的 Python/NCCL 退出清理。
正常结束、单进程异常及人工中断保持原退出语义；这不把数据错误加入自动重试白名单，
也不绕过异常或写入成功 checkpoint。已提交 checkpoint 与本地 SQLite 日志保留。

CUDA 训练/验证的 DataLoader 使用 `spawn`，不在初始化 CUDA 后 `fork` 继承驱动句柄及
W&B writer 锁；CPU 训练和零 worker 保持原行为。每个 rank 的
`failure_diagnostics/rankN/` 循环保留最近 8 个批次的 episode/frame、状态/指令 padding、
图像/状态/基准指令有效窗口、计算阶段及 CPU/CUDA RNG；不保存图像或模型副本。
未捕获异常保存 `failure.json` 完整 traceback，独立 CPU 子进程采集 `nvidia-smi.txt`
和 `driver_query.json`（查询限时 10 秒，不阻塞失败 rank 或恢复器）。诊断写盘失败不覆盖
原始异常；即使日志管道已关闭，失败 rank 也非零退出。手工设备映射的容器需提供匹配
宿主驱动的 `nvidia-smi` 及 NVML 库；缺失/超时会明确记录，不作为硬件根因的证明。

恢复只读取本 run 的 `checkpoints/last` 提交点，忽略更新的未提交目录；该提交点若已损坏，
就停止并保留现场，不静默回退到更早目录，以免旧状态与新目录混杂、影响后续滚动清理。
校验 step、W&B 身份、必需配置/processor/metadata、模型与 optimizer/RNG safetensors 的
头部和文件长度；这不是张量内容 SHA 校验，原训练入口仍负责
基座指纹和训练契约验收。缺少完整恢复点就停止，绝不从 0 开始或删除 checkpoint。
若显式原地更新了数据/监督，至少须先保存一个更新后的 checkpoint，才能自动恢复，
避免回退至旧训练目标。显式总步数、GPU/端口/batch、W&B mode 保留，其余配置继承 checkpoint。

恢复器位于 CUDA 进程之外，使用同一代码快照、优化器、scheduler、RNG 和 W&B run ID；
`cuda_recovery_events.jsonl` 保存失败日志路径、恢复点和次数。单 run 有排他锁，防止重复恢复器。
排他锁位于输出根目录的 `.<run名>.cuda_recovery.lock`；监督器不提前创建新 run 目录，
避免与新训练的输出防覆盖检查冲突。已有训练输出仍须显式 resume，不绕过防覆盖检查。
历史源码快照和已经运行的进程不会被本地代码修改自动替换，需在其下一次启动时接入。
GPU 致命错误若发生在 checkpoint 保存中会直接上抛，交给进程级恢复，不进入写盘重试循环。

## Reset 目标选择（front / middle / back）

新训练由统一入口默认启用 `action_predict_reset_preset=true`；原有 13D flow 动作、
`arm_reset` gate 和 complete 语义不变。目标选择使用独立的共享候选评分头与 CE loss，
只在语义视图物化后的有效 reset 帧计算，排除 padding 和 RTC 已知前缀。
无 reset 的抓取片段不产生此项 loss，也不会按任务名强塞 front/back 标签。

训练前在本地准备监督（正式入口，默认只审计，加 `--write` 才写入并刷新数据台账）：

```bash
bash ../data_postprocessing/lerobot/prepare_reset_presets.sh --dataset /绝对路径/数据集
bash ../data_postprocessing/lerobot/prepare_reset_presets.sh --dataset /绝对路径/数据集 --write
```

生成器从已有 `raw_nonvisual` 的 `/arm_target_pos` 控制目标识别完整 reset 操作，
仿真则从 manifest 明示的 accepted shard `raw_audit` 中读取
`arm_joint_target_dispatched`，先验证逐帧关节反馈与训练 episode 对齐，再识别原始
完整 reset 操作的最终下发目标，映射到清洗后的 reset 范围。反馈仅用于对齐，不用于猜目标。
可用 `--workers 4` 并行审计；原始证据仍只在本地读取，远程只同步生成侧车。
排除启动 latched 消息，复现转换采样原点；不读 rosbag、不使用实际关节状态或任务名猜目标。
末端命令需唯一匹配 preset（最多 0.03 rad），中断、未知目标或无法区分的切换保留为 unresolved。
训练若实际采到既无已识别目标、也未列入审计 `unresolved` 的 reset 会报错，不回退 middle。
统一默认 `reset_preset_unknown_target_policy: mask_audited_unknown`：生成器无法唯一辨认的
reset 目标记录到侧车 `unresolved`，训练自动仅屏蔽这些帧的 preset 分类 loss，
原动作、padding 和 complete 监督均不变，无需按数据集逐次确认。
未审计的缺失目标仍报错，不默认 middle、不屏蔽动作 loss，也不丢弃整个 episode。
显式 `error` 可用于严格审计；旧 checkpoint 显式保存的策略仍按普通 resume 契约恢复。
策略随训练配置保存，侧车随 checkpoint 保存。
`meta/reset_presets.json` 绑定转换 manifest 与 action parquet 的 SHA256；数据变化必须重新审计，
生成器拒绝覆盖旧侧车。数据不需重转、不传视频或 raw_nonvisual；远程只需同步该侧车及原训练数据。
checkpoint 保存侧车与 hash；普通 resume 不允许偷偷更换监督。

catalog 位于模型 config 的 `reset_preset_catalog`，ID 只在该 catalog 内作类别索引，
不进入归一化或 flow MSE。共享评分器按候选关节目标打分，候选数可扩展，参数量与 flow 维度不变。
扩展目标仍需真实监督与训练验证，不承诺未见过的新 preset 可以零样本可靠执行。
主线 profile 继续严格校验原参数结构，并独立校验新增选择头的六组权重。

旧 checkpoint 缺少选择头时仍可加载，reset 固定使用 middle；普通 resume 保持其旧结构，
不会静默创建随机选择头。新 checkpoint 声明有选择头却缺权重、缺 catalog 或输出非法 ID 时拒绝部署。
推理结果通过独立 `arm_reset_preset_id` 和 checkpoint catalog 传给执行端，不改变物理动作归一化。
切换 catalog/是否启用选择头会触发完整重载，不沿用不匹配的热切换。
ROS `VLAWholeBodyTarget` 当前为 v3（物理工具姿态 + preset 名称及六关节目标），
部署前需重建两侧消息与 Bridge/客户端；v1/v2 旧命令拒绝执行，不能与 v3 混用。
旧模型没有 selector 时，由新版客户端明确选择 middle，不能靠旧版 ROS 命令兼容层实现。
模型服务 TCP v2 统一处理历史模型的输入／输出工具轴转换，执行端不再重复补角。
提交代码不自动重启现有服务或训练，实际部署状态须单独核验。

## 监控与 F 盘保护

监控由 Codex 前台低频执行 `status`，不安装后台脚本、定时器或自动重试服务。
发现 wholebody_F 可用空间低于 `.env` 中的阈值后，再显式执行：

```bash
bash training_plan/cluster.sh archive-f-checkpoints
```

该命令优先处理非最新两份的整万 checkpoint；若空间仍低于目标且整万点已耗尽，
再处理每个任务次新的完整滚动 checkpoint。每个任务的远端最新完整恢复点永远保留。
所有候选会先在 F 的同一文件系统内建立原子硬链接快照，再从该稳定快照同步到本地。
这样训练进程即使在传输期间按滚动保留策略删除原 checkpoint，也不会造成半份传输。
远端快照和本地文件会逐文件做 SHA256 比对；完全一致后，才精确删除对应原 checkpoint
及其临时快照。
# 模型工具轴选择与历史兼容

新训练默认 physical，无需手动选择。可在 `.env` 用 `MODEL_EE_FRAME=legacy|physical`、
直接脚本入口用 `--model-ee-frame=legacy|physical` 或 Python 的 `policy.model_ee_frame`
显式覆盖。留空时，新训练解析为 physical；普通 resume 始终继承 checkpoint，
不会把新训练的默认值应用到旧模型。
工具轴不属于数据配方或监督 preset；同一混合来源数据可供两种模型约定使用。

数据读取以 `meta/ee_frames.json` 的逐录制声明适配完整状态和动作历史，
在相对动作生成与归一化之前统一为本轮模型工具轴。直接遍历 HF 数值的统计入口采用
同一个适配器；需要变化的姿态统计从转换后数值计算，不套用另一工具轴的分位数。
数据文件不被改写，也不复制视频或派生另一套 training 数据。

新 checkpoint 的部署 metadata v11 必须包含 `model_ee_frame` 和
`ee_frame_contract=same_tcp_tool_rx_minus_90_v1`，并与 config/processor 一致。
历史 v10 无该字段的 checkpoint 在 resume/部署时按 legacy 解释；普通 resume
不能改变工具轴，显式不一致会报错。新格式缺失契约或非法值不按历史规则吞掉。
公共机器人服务始终输入输出 physical，服务按模型 metadata 决定是否补偿；
相对动作须在模型约定中先解码成绝对目标再转换，RTC/历史/anchor 使用相同约定。
历史发布物补齐全 legacy 元信息不改变原发布身份或 checkpoint 的锁定路径。

### EE 差值的回退基线（2026-12-03）

正式新训练默认 `EE_REFERENCE_FALLBACK=supervision_mount_v1`（直接入口参数
`--ee-reference-fallback=supervision_mount_v1`）。Python 直接构建配置须显式设置
`policy.ee_reference_fallback`；该字段的类默认值保留旧 checkpoint 兼容含义，不能当作新训练默认。

有有效的模型可见历史 EE 指令时，仍使用最后一条有效指令，历史与未来监督来自同一来源。
没有有效历史时（启动、inactive/reset 后等），按监督来源选择同一安装位置约定：

| 监督来源 | 回退基线 |
| --- | --- |
| `recorded_action` 原始 EE 指令 | 将保存的实测 EE 位姿换算到该录制的采集 IK 安装位置 |
| `control_action` 关节指令 FK | 保存的实测 EE 位姿，沿用同一 derived/FK 安装位置 |

原始监督分支只平移回退参考：`state.xyz + Ry(pitch) Rx(roll) (collection_mount − derived_mount)`。
旋转、实际状态输入、原始监督列和有效历史指令均不改写；不是给轨迹强制归零。
安装位置取 `meta/arm_mounts.json`，按原始录制身份与 conversion manifest 严格对照，
不根据文件日期猜，也不对所有来源硬加6cm。缺失/矛盾元数据直接报错，不启动训练。
辅助 mount delta 只用于预处理，消费后移除，不增加网络输入维度。

训练/验证读取、精确 transformed-action 统计及正式开环评测使用相同变换。
统计量保存回退版本与安装侧车 SHA256，拒绝旧统计量混用；checkpoint config、processor、
deployment metadata 同时保存契约。开环图使用预处理实际选中的参考点解码，
`current_ee_anchor` 兼容字段名现在表示真实选定参考，不一定是实测状态。
有 reset 目标历史的评测从被测数据集的审计侧车附加输入，必要时显式传
`--reset-preset-sidecar=/path/to/reset_presets.json`，必须通过数据哈希校验。

部署的反馈、执行指令历史和输出目标均使用**当前控制器**的 physical 位置约定；
该分支的 collection/live 与 derived/live 相同，安装偏移为0。不得把历史录制的旧安装平移
套到实机包上。RTC 沿用真实 anchor 重锚，工具轴 legacy/physical 适配仍独立执行。

旧 checkpoint 缺字段按 `physical_state_v0` 原样解释，普通 resume 继承原契约，
不套新训练默认；不允许通过改 config 或混用统计量伪装成已修复模型。
权重初始化也校验此身份。采用修正监督需新训练或显式升级续训，并重新生成统计量；
只更新服务代码不能消除旧权重已学到的偏差，不改原数据或旧 checkpoint。

从旧模型继续训练时，须显式设置 `--ee-reference-fallback=supervision_mount_v1`、
`--resume-new-run-name=<新run>`、`--resume-with-updated-dataset=true` 和
`--resume-with-updated-training-objective=true`。该入口仅放行 v0→v1，保留模型、
optimizer、scheduler、RNG 和原训练步数；重测统计量并建立新的 W&B run，不覆盖原 run。
数据可保持原发布物不变；dataset 更新开关在此用于显式重建数据派生统计量。
其他 I/O、监督来源、历史输入或工具轴同时变化仍拒绝。普通 resume 不传该显式升级参数。
# EE 基准输入协议（2026-12-09）

新训练正式入口默认 `ee_reference_input_mode=ee_reference_only_v1`，
`action_history_enabled=false`。保留原 32D command projection 和 EE 9D 的原槽位、
编码与归一化；非 EE 通道在归一化后置零。仅输入一个有效 EE 基准 token，
不再输入底盘、夹爪、模式或 reset 目标等历史指令上下文。

基准仅取前一个模型控制步的 active EE 指令；该步 inactive/reset/无有效记录时，
用当前实测 EE。不得跨过 inactive 去搜索更早 active 指令。原始 action 监督下，
训练 fallback 沿用 recording-keyed 安装约定换算；在线部署沿用实时物理控制坐标。
输入基准、delta 编码和输出还原使用同一基准；状态历史随机采样仍独立保留。

旧 1106 和两项 1108 历史模型按冻结内容身份保留原 12 帧完整指令及时间编码；
无历史模型不受影响。1130 起旧 full-command checkpoint 不能直接推理。
显式迁移入口如下，原 checkpoint 不改写，复用模型/优化器/调度器/RNG 和 step，
重新测量新 delta 监督统计，并保留原 EE 输入归一化：

```bash
bash train_vla_pi05.sh --resume-checkpoint=/path/to/checkpoints/063000 \
  --resume-ee-reference-only=true --resume-new-run-name=bin_ee_reference_only_100k \
  --steps=100000 --gpu-id=0,1,2,3
```

迁移不需要 `--resume-with-updated-dataset`。新 checkpoint 保存迁移来源记录，
但迁移标志被消费，后续自动恢复使用普通 resume。新保存的模型可按新协议推理；
仅改旧配置/metadata 标签而未更新统计及处理器的模型会被拒绝。

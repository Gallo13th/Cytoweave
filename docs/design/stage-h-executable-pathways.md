# Stage H：真实通路的可执行化（设计稿）

> 状态：规划与设计；本文不宣称实现或开放任何真实数据能力。Stage H 首要目标是把有出处的反应结构转成可审计、可模拟的模块；结构证据与动力学假设分层保存。

> 实现与验收状态见 [Stage H 实现说明](stage-h-implementation.md)（H-1 至 H-5 已实现，离线 verify/CI 已接入）。

## 1. 决策摘要

选用**人类（Homo sapiens，taxon 9606）胞质糖酵解 HK/PFK/PK 控制切片**作为 Stage H 首个生物系统。它是三个生理不可逆入口/控制反应构成的有意断开的子网络，而不是声称已闭合的完整糖酵解。选择依据是已有 Reactome 人类糖酵解 pathway R-HSA-70171 明确限定胞质，且描述 PFK1 的生理不可逆步骤；Reactome HK1 记录 R-HSA-5619056 描述葡萄糖 + ATP → G6P + ADP；已有人类调控证据支持 G6P 对 HK 的产物抑制、ATP/AMP 对 PFK1 的别构调控。PK 环节是否纳入首版要求在快照审查中确认物种、同工酶、方向、化学计量与直接调控证据，否则降为扩展项。

| 设计决定 | 选择 | 边界 |
|---|---|---|
| 物种/细胞环境 | 人类，胞质；首版采用一般生化上下文，不伪称某一细胞型 | 不混用果蝇、按蚊或 PBMC 观测 |
| 结构来源 | 固定 Reactome snapshot；Rhea 用于反应方程/方向交叉核验 | 每条反应都需要确切来源 ID 和 exact entity mapping |
| 调控 | 经文献/审校数据库逐条记录的代谢物调控证据 | 不能把图示弧或邻接关系自动变成动力学效应 |
| 动力学 | 版本化 kinetic overlay，参数附单位及证据类别 | overlay 不冒充数据库数据；缺失时不可执行 |
| readiness | 声明 overlay 的确定性合成模拟可 `simulate_ready=true` | `fit_ready=false`、`identify_ready=false`、G4 `NO_GO` |

## 2. 证据与系统边界

已核实的 Reactome 人类实体 ID：R-HSA-70171（Glycolysis pathway）、R-HSA-70420（HK1/2/3、GCK 催化葡萄糖磷酸化的反应；需选定 HK1 后才能定 isoform-specific mapping）、R-HSA-5619056（HK1 缺陷 pathway）、R-HSA-5621888（疾病相关 HK1 失活反应，不能误作正常催化反应）。通路说明指出全部反应在胞质，HK 反应方向为葡萄糖 + ATP 到 G6P + ADP；疾病反应仅作边界识别，不纳入正常模块。

外部参考：Reactome [Glycolysis R-HSA-70171](https://reactome.org/content/detail/R-HSA-70171)、[HK1 缺陷 R-HSA-5619056](https://reactome.org/content/detail/R-HSA-5619056)、[HK1 失活反应 R-HSA-5621888](https://reactome.org/content/detail/R-HSA-5621888)。人类 PK/PFK/HK 正常催化事件 Stable ID 必须从 release 98 Content Service 查询并复核后写入新固定快照；此设计不猜测未核验的 reaction ID。调控文献作为待固定证据：HK 的 G6P product inhibition、PFK1 的 ATP inhibition / AMP activation 应各有 DOI/PMID、具体酶/物种/条件、证据摘录定位及人工审查状态。没有直接证据的调控边只保留 evidence-only。

| 状态/物种 | 变量（建议 canonical） | 处理 |
|---|---|---|
| 核心池 | Glc、G6P、F6P、F16BP、PEP、Pyr | 六个状态变量；需经反应矩阵验证边界秩与守恒 |
| 能量/辅因子 | ATP、ADP、AMP、Pi | 首版显式 buffer closure，固定浓度并记录近似；不做能量稳态声明 |
| NAD(H) | NAD、NADH | 若纳入 GAPDH 至 PK 中间步，显式缓冲或加状态；首版建议把 GAPDH/TPI/PGK 等中段压缩或不建反应 |
| 边界通量 | glucose supply、pyruvate sink | 显式 boundary declaration 与方向；不当作观测到的通量 |
| 排除项 | 转运、线粒体、糖原分支、疾病反应 | 明确 rejection/exclusion ledger；不隐式闭合 |

严格的 HK/PFK/PK 直接反应子集彼此不连续（PFK 产物并非 PK 底物）。因此首个可执行闭合模块应是**HK→PFK 的连续入口切片**：状态 Glc/G6P/F6P/F16BP，缓冲 ATP/ADP/AMP/Pi，另用 F16BP 边界 sink 作为显式出口。PK 保留在所选 pathway 的下游证据目录，作为后续扩展，只有中间反应和 cofactors 被真实明确地纳入后才接通。此边界使模块不声称“完整糖酵解”或总碳守恒；只认证内部映射列对应的线性守恒关系，并说明 boundary 流破坏整体守恒。

## 3. 适配器审计与目标

当前 Reactome `pathway_source` 固定 release 与字节摘要、支持 exact entity map、重复记录冲突、独立 `KineticOverlay`，适配器主要面向反应输入/输出。Reactome fixture 为 release 98，现有例子不等于已支持成熟调控/多区室语义。Reactome snapshot maker 保留 `catalystActivity`、`regulatedBy`、`compartment`、`category` 等原始字段，但结构化解释、方向/可逆性、调控类型与证据、black-box/transport 等需要加强。

| Reactome 对象 | Stage H 处理 |
|---|---|
| Reaction / input / output | 参与物角色、整数/有理计量、来源对象 ID 与版本保全；方向须显式，方向未知阻断 |
| catalystActivity | 转成 catalyst evidence record；蛋白/复合物/基因关联保留多对多，不据此生成动力学参数 |
| regulatedBy | 记录调节者 ID、正/负调节类型、靶 reaction ID、原始证据引用；无方向或类型不明时 evidence-only |
| transport / 多 compartment | 每个实体带 compartment；第一版若跨区室则拒绝执行，禁止把同名物合并 |
| black-box / disease / inferred | 保留原始来源和分类；非正常具体 reaction 不生成可执行通道 |
| 货币代谢物 | ATP/ADP/NAD/Pi 等不可静默删除；必须建动态状态、显式 buffer closure 或报告阻断 |
| 来源 | source URL、release、retrieved_at、原始 payload SHA、投影版本、license 与记录 digest 全链路可回溯 |

Rhea 现有模型要求左到右方向，参与物是 ChEBI ID + 正整数系数，具有 UniProt enzyme evidence、taxon、evidence codes、catalyzed/physiological Rhea IDs，且 snapshot/map 各自 digest。当前角色由 reactants/products 隐式表示；需扩展可逆方向、participant role（substrate/product/cofactor/currency/catalyst）、有理化学计量、多 compartment、EC 与 enzyme association 的证据类型。Rhea master / directional IDs 必须分清；可逆反应只有在采用的方向有来源依据且明确投影后才可执行。UniProt/EC 只作多对多证据，绝不把 EC number 解析成单一酶。exact mapping 必须包含来源 namespace+ID+版本、target canonical ID、relation=exact、证据、物种/compartment；ChEBI 主体异构体或质子化状态映射不可无证据合并。

## 4. KEGG E4（synthetic + local-only）

先做 CC0 自制 KEGG-like schema fixture，再实现读取真实 KEGG 用户本地数据的 adapter。真实 KEGG 不得通过 CI 网络下载、写入 fixture 或分发。local-only 路径在用户显式给定文件、许可/使用约束、release 与 SHA-256 后运行；输出报告不能泄出原始 KEGG payload。对象设计仿 Reactome：`KeggSnapshot`（release、organism、pathway ID、file digest）、`KeggEntityMapSpec`（exact map）、`KeggReaction`（方程、方向、参与者、计量、compartment、enzyme evidence）、`KeggPathwayProjection`、`KeggAdaptationReport`（conflicts/readiness/exclusions）。结构适配器不接收 overlay 参数；组装执行时由独立 overlay registry 按 source reaction identity/version 匹配。

| 输入/情形 | 判定 | 原因 |
|---|---|---|
| organism-specific pathway + compound + 明确方程/方向/计量 | 支持 | 精确投影、版本化 pathway membership |
| reversible 无方向决定 | 拒绝执行 | 不能猜方向或双向质量作用律 |
| KGML regulation arc | evidence-only | 调控边不是反应 |
| KO、glycan、drug 自动展开 | 拒绝 | 不推断具体实体/基因/状态 |
| 多区室转运 | 首版拒绝 | compartment 和跨膜机制不闭合 |
| currency metabolite 被静默删除 | 拒绝 | 守恒与速率语义被破坏 |
| EC → 单一 enzyme | 拒绝 | EC 与蛋白/复合物多对多 |
| “not detected” 删除反应 | 拒绝 | 观测缺失不是机制缺失 |
| 非 exact 或多义 entity map | 不生成模块 | entity identity 不充分 |
| 缺 kinetic overlay | `simulate_ready=false` | 不默认 mass action/任意速率 |

## 5. 独立 kinetic overlay 契约

Overlay 单独存为可校验、可版本化数据对象；至少包括 overlay_id/version、target source + release + reaction stable ID/version、equation/direction digest、参数记录、RateDAG、单位系统、证据引用、assumption、author/reviewer、created_at、overlay digest。每个 rate constant、Km、kcat、Vmax 等参数必须有 value 或显式 unbound binding、单位、物种/组织/温度/pH/assay 条件、证据类别（measurement/literature/declared-synthetic）、DOI/PMID/数据集定位及许可。数据库结构记录不能成为 kinetic evidence。

| 校验 | 规则 |
|---|---|
| coverage | 每条 executable reaction 恰有一条兼容 overlay；多候选冲突显式拒绝 |
| units | 参数量纲与 RateDAG 及状态量纲一致；转换显式、可复核 |
| domain | 正速率参数严格 >0；浓度/亲和常数 >0；有限数值；禁止 NaN/默认值 |
| DAG | 无环；所有输入、状态、参数均声明；端口单位与 reaction rate 匹配 |
| evidence | 结构/调控证据和 kinetics evidence 不混字段；synthetic overlay 显著标记声明假设 |
| execution | 缺失 overlay 不构建 executable module；overlay 改动改变 digest，结构 digest 不变 |

缺少实验参数时只允许维护者声明一个**synthetic/demo overlay**（每个参数仍需单位、合理正值和来源类型=declared-synthetic）；不得声称是数据库测量或真实生物参数。overlay 可绑定一组确定演示值供 ODE demo；科学有效性并不由能运行推得。

## 6. 端到端链路、守恒及门禁

`pinned source snapshot → adapter + exact map → structural PathwayModuleSpec → independent overlay validation/binding → AssemblyPlan/assemble_pathways → ProblemSpec → deterministic ODE simulation → conservation certificate/report`。每步报告输入 digest、输出 digest、冲突、排除项和 readiness。边界 closure 要求明确的 buffer、source/sink 与单位，`AssemblyResult` 的 constraints/certificates 再验一次。

| 能力 | 模拟 overlay 演示 | 真实结构 + 无实测 kinetics |
|---|---:|---:|
| `module_ready` / `assembly_ready` | true（全部契约通过时） | 可 true |
| `simulate_ready` | true（明确声明 synthetic overlay + 完整边界） | false |
| `fit_ready` / `identify_ready` | false / false | false / false |
| G4 integration decision | `NO_GO` | `NO_GO` |
| 可声明结论 | 代码路径执行且守恒证书通过 | 结构证据审阅/观测映射 |
| 禁止结论 | 真实通量、真实动力学、参数识别 | 真实拟合、跨物种绑定、绝对浓度 |

确定性 demo 固定初值、buffer levels、overlay parameters、容差、solver/version 与采样时刻，报告 model/module/plan/overlay digests、state/channel 顺序、质量守恒残差。守恒证书只覆盖声明的内部反应矩阵 `N` 的左零空间 `LᵀN=0`；边界 source/sink 与被固定 buffer 不得伪装为守恒状态。Notebook 仅展示这条链、拒绝案例和 readiness 字段，不读取既有异种观测 fixture 做拟合。

## 7. 夹具、许可与 provenance

| 夹具 | 来源/许可 | SHA 与处置 |
|---|---|---|
| 新 Reactome 人类 HK/PFK/必要中间反应 snapshot | Content Service；按当前数据源政策核验 Reactome License/CC0 适用范围 | 固定 release、URL、retrieval time、源 response bytes SHA、投影 digest；最小所需字段 |
| Rhea 反应补充 snapshot | Rhea/ChEBI；Rhea 与 ChEBI 许可分别审查 | directional/master IDs、原始下载 SHA、license text/version |
| UniProt 酶证据 | UniProt CC BY 4.0 | entry version、taxon、accession、证据码、下载 SHA |
| regulation evidence manifest | 文献或允许再分发的公共 curated source | DOI/PMID、精确片段定位、证据级别、license；不复制受限全文 |
| `kegg_like_cc0/` fixture | 项目手写 synthetic 数据 | 明确无真实 KEGG 派生内容、CC0、固定 schema/version/SHA |
| local KEGG user input | 用户本地授权数据 | 不入库、不上传、不进 CI；报告只留路径别名、release、SHA、license 声明 |
| kinetic overlays | 项目声明或可再分发的参数证据 | 独立文件 digest；参数级单位与 evidence provenance |

重建脚本在 `tools/data/`，输出不得覆盖既有夹具；verify 工具离线检查 schema、来源摘要、许可清单、projection 与 adapter digest。联网只用于维护者主动获取固定新快照；CI 完全离线。Reactome/Rhea fixtures 依 `docs/data-sources.md`：完整源不入库，只有许可允许的确定性最小投影可提交。

## 8. 实施工作包（依赖顺序）

工作包为后续实现规划，文件范围互斥；每包应在独立 focused session 实现，先更新契约与测试再合入。Acceptance command 是预期命令，不代表本设计稿已运行。

| 顺序/包 | 规模 | 范围与验收 |
|---|---|---|
| H-1 结构 schema 与 Reactome/Rhea 增强 | L | `src/cytoweave/pathway_source.py`、`rhea_source.py`、新对应测试；加入 direction/compartment/regulation/catalyst/role/exact-map 语义与拒绝码。`python -m unittest tests.test_pathway_e2 tests.test_rhea_source` |
| H-2 固定人类结构夹具与 builder | M | 新 `tools/data/make_stage_h_reactome_snapshot.py`、`tools/data/make_stage_h_rhea_snapshot.py`、`tests/fixtures/stage_h_human_glycolysis/`、`tools/verify/verify_stage_h_fixtures.py`；验证 release/SHA/license/物种/ID。`python tools/verify/verify_stage_h_fixtures.py` |
| H-3 kinetic overlay registry 与模块执行 | L | 新 `src/cytoweave/stage_h_overlay.py`、`stage_h_pathway.py`；新 overlay fixture、测试；独立 digest、单位/正性/DAG/coverage、buffer closure、assembly、ProblemSpec、simulate-ready 门禁与守恒证书。`python -m unittest tests.test_stage_h_overlay tests.test_stage_h_pathway` |
| H-4 KEGG E4 synthetic/local adapter | L | 新 `src/cytoweave/kegg_source.py`、`tools/data/make_kegg_like_fixture.py`、`tests/fixtures/kegg_like_cc0/`、`tests/test_kegg_source.py`；local-only 输入、无网络/写回、完整 rejection matrix。`python -m unittest tests.test_kegg_source` |
| H-5 demo、集成门禁、文档与 CI | M | 新 `notebooks/stage_h_executable_pathway.ipynb`、`docs/design/stage-h-implementation.md`、verify/CI 仅接入离线命令；确定性重放、声明 overlay 执行、G4 NO_GO。`python tools/verify/verify_stage_h_demo.py` |

跨包总验收由实现者在专门集成轮执行：`python -m unittest tests.test_pathway_e2 tests.test_rhea_source tests.test_stage_h_overlay tests.test_stage_h_pathway tests.test_kegg_source`；全量测试不属于本设计工作。风险/停止条件：调控证据不能对应确切酶/物种/条件、Reactome release 字段缺失、许可不允许派生分发、exact map 不唯一、边界矩阵无法解释、solver 不确定性破坏复现时，停止对应执行范围；保留结构 evidence-only，禁止用默认值绕过。

## 9. 待维护者决定

| 决策 | 推荐默认 | 影响 |
|---|---|---|
| 物种与系统 | 接受人类胞质 HK→PFK 连续入口切片；PK 作为后续 | 固定 snapshot IDs、entity map、缓冲/边界 |
| 新 Reactome snapshot | 授权维护者主动查询 release 98 或当期 release，并逐条 review | 只有快照可复核后才能把 ID 清单锁入 fixture |
| KEGG local path UX | CLI/API 显式 `--local-kegg-file`，绝不自动下载 | 输入授权、摘要、报告脱敏约定 |
| 调控证据标准 | 至少一条可定位 primary literature 或 curated reviewed evidence；物种/同工酶/条件对应 | 决定哪些 edge 是 evidence-only、哪些可进 rate law |
| kinetic 参数证据 | synthetic overlay 首轮可演示，绝不解读为实测 | `simulate_ready` 范围仅限声明演示 |
| 既有 observation fixtures | 仅作独立 observation-layer 示例，首版不用于该人类通路绑定 | 避免果蝇/按蚊/PBMC/HeLa 跨上下文拼接 |
| PK 与完整性 | 先做 HK→PFK，接受人为切片与出口 boundary | PK、NAD 与中段反应纳入另一个有独立 scope 的迭代 |



## 10. 实施审阅清单与风险拆解

### 10.1 结构审阅顺序

实施者固定来源前先从 Reactome Content Service 查询 release 与 pathway hierarchy，再请求 pathway children / contained events，最后逐个查 reaction record。要求记录请求 URL 与 response SHA，避免只凭显示名猜 stable ID。每个保留记录应在 source ledger 里有 source reaction ID、version、species taxon、compartment、schema class、catalyst、input/output、regulatedBy、review status。对于一个反应存在多个 isoform catalyst 的情况，须选择组织适用的 protein/gene entity 或保留未分辨复合催化剂；不得凭“HK”字样硬绑定 HK1。

在 release 98 下已可作为初步候选的正常胞质事件包括 Reactome R-HSA-70420（HK 汇总同工酶）、R-HSA-70471（GPI 正向异构化）、R-HSA-70467（PFK tetramer 正向反应）及对应逆向 R-HSA-70475。R-HSA-70467 的 Rhea cross-reference 为 RHEA:16110，R-HSA-70471 对应 RHEA:11817，R-HSA-70475 对应 RHEA:11818。必须重新按目标固定 release 核对；这些 ID 是候选证据索引，不表示现有 fixtures 已含有它们。PFK 正向反应内容说明其生理不可逆、胞质定位及 ATP/citrate/F2,6BP 调节；这些调节的具体条件与 isoform specificity 要在证据 manifest 分别审定。

HK1 的 G6P product inhibition 证据可引用人重组脑 HK1 研究 PMID 10387081、PMID 9493266；前者同时报告 phosphate 可解除抑制。因此若 HK1 pathway 选 G6P inhibition，不可把 Pi 假设漏掉。PFK isoform/动力学文献 PMID 33141153（DOI 10.1042/BCJ20200656）直接比较人类 PFK-M/L/P 的底物动力学，可支持人 PFK 参数 overlay provenance；不能把一个 isoform 参数不加说明地给所有组织。Reactome 对应 [R-HSA-70467 文档](https://reactome.org/ContentService/exporter/document/event/R-HSA-70467.pdf)，[R-HSA-70471 文档](https://reactome.org/ContentService/exporter/document/event/R-HSA-70471.pdf)，以及 Rhea [RHEA:16110](https://www.rhea-db.org/rhea/16110)。

### 10.2 方向与计量复核

对每个 Rhea link 需确认其方向 ID 与 master ID 的对应、主反应 equation 中的可逆箭头、参与物 balance 与 Reactome input/output 的一致性。Reactome 只给 input/output 不充分表达可逆性时，方向值应来自对应 Rhea directional record 或经审查的 reaction semantics；来源矛盾则 blocking conflict。系数应使用精确整数/有理数，而非浮点容差下的近似；跨 source 合并只按 exact chemical identity 和 compartment 完成。

H-1 的拒绝码需稳定且可读，至少涵盖：`E-DIRECTION-001` direction ambiguous；`E-COMPARTMENT-001` compartment mismatch；`E-MAP-001` missing/non-exact map；`E-ROLE-001` participant role ambiguous；`E-REGULATION-001` regulation unsupported for rate law；`E-STOICH-001` malformed/imbalanced stoichiometry；`E-OVERLAY-001` incomplete overlay；`E-EVIDENCE-001` evidence provenance incomplete。支持 evidence-only 的记录不算 blocking module error，报告需区分 module exclusion 与 source-data failure。

### 10.3 G1 对照与不迁移事项

既有 Stage G1 是 *Drosophila melanogaster* 的 Rhea 19890/24401/25099 小切片，四状态 UMP/UDP/UTP/UDP-glucose，ATP、ADP、glucose-1-P、PPi 等缓冲物种及任意声明 kinetics。其 demonstration 说明 ODE assembly 与守恒检查已有可复用模式，但 readiness 明确将 `simulation_ready=false`、`fit_ready=false`、`identify_ready=false`；rates 不代表测量或估计值。它是 adapter/overlay/closure 的实现参考，不是人类糖酵解结构或调控证据。现有 Reactome release98 fixtures 是绑定型反应子集、没有可用 regulation graph；新鲜 snapshot 是 H-2 的前置，不应通过旧 MAD1/组学 fixture 借 ID 伪装成人类代谢证据。

### 10.4 模块执行细节

Overlay binding 应以 reaction identity tuple 匹配：`(source, organism, release, stable_reaction_id, direction_digest, entity_map_digest)`。相同反应不同 release 或不同 participant map 不自动共用 kinetic parameters。`ParameterEvidence` 记录 reference locator（PMID/DOI/table/figure/page）、assay species/tissue、temperature、pH、buffer composition、enzyme construct/isoform、parameter definition、value/unit 与 review state；缺的实验条件标记 `unknown` 而不填合理猜值。数据模型需区分测量值、文献二次引用、拟合估计和演示绑定值。

Simulation demo 单独提供一个 `ProblemSpec`，所有状态初始条件与 buffer levels 明确声明，时间轴使用物理时间单位，输入/输出的 boundary flux 都有 owner。Solver 固定算法、容差、最大步数、软件版本并把关键选项写入结果 provenance。数值守恒检查同时报告解析左零空间证书与轨迹残差：解析证书是结构性质，轨迹残差只是数值执行校验；两者不能互相替代。

### 10.5 风险与停止规则

| 风险 | 发现信号 | 处理 |
|---|---|---|
| 结构记录只保留 display name | 无稳定 ID/version 或只用名称匹配 | 阻断 adapter 输出，补齐 ID ledger |
| HK 汇总反应造成同工酶歧义 | catalyst 同时列 HK1/2/3/GCK | 保留多对多 catalyst evidence；切片选择须有 context rationale |
| PFK 别构模型条件外推 | 只知 isoform、不知 tissue/condition | 限于 synthetic demo 或标注 literature hypothesis，不声称生理预测 |
| Buffer 选取切断化学计量 | ATP/ADP/AMP/Pi 固定且反应反复消费 | 明确 closure、单位和适用短时尺度；避免长期稳态解释 |
| Source license 范围不清 | 许可无法确认衍生记录再分发 | 不提交该快照；只保留 acquisition tool 与 local-only manifest |
| E4 local input 意外进入日志 | 绝对路径/原始记录出现在 report | 报告脱敏，阻断上传/测试 artifact 收集 |
| 新 adapter 改变旧快照语义 | 原测试 digest/readiness 变化 | 版本化 schema，不迁移旧 fixture、不放宽旧 gate |
| 宣称完整糖酵解 | HK→PFK 切片缺中段却称 pathway complete | API/module name 和 demo 标题均标明 slice/boundary |

### 10.6 验收报告最小字段

集成 verify 输出一份机器可读报告：`design_schema_version`、source release/digest/license、selected stable IDs、species/taxon、compartments、mapping digest、regulation evidence IDs、overlay ID/digest、parameter unit validation、state/channel order、buffer closures、boundary ports、conservation matrix/rank/nullity、assembly digest、ProblemSpec digest、solver configuration、simulation digest、readiness flags、G4 blockers、excluded records and reasons。验证器以退出码区分 schema failure、source drift、mapping conflict、overlay failure 与 claim violation。所有报告都可以离线重放，不需连接 Reactome、Rhea、KEGG 或文献服务。

### 10.7 变更控制

数据源 release 更新、entity map 改动、overlay 数值变化、边界变化分别产生独立版本/摘要；任何一项变化都应使对应下游 digest 改变，并在差异报告中说明原因。反应快照重建是维护者明确操作，不是 CI 自动刷新。Notebook 只能引用已审核 fixture 和 overlay，不允许在运行时抓取 Web API。license notice 与 source attribution 随 fixture 一同维护。

### 10.8 维护者实现前检查

实现启动前逐项登记：

- 当前本地分支与工作树干净状态，确认 H 包文件范围无冲突。
- 确定 snapshot license 具体解释与 NOTICE 更新责任人。
- 记录 Reactome release endpoint 的原始响应字节和检索日期。
- 逐一比对稳定 ID、版本 ID、物种与 compartment。
- 把 evidence-only 的调控边与 executable rate law 分开 review。
- 确认方向映射的 Rhea directional ID、master ID 和方程箭头一致。
- 复核每个 exact entity mapping 是否同分子、同 compartment、同物种上下文。
- 检查 overlay 参数单位能否推导出模型 rate unit。
- 审核 synthetic overlay 数字是否有显著非实测标签。
- 证明 boundary flux 与固定 buffer 的变量所有权唯一。
- 在离线环境重放 fixture builder 的确定性输出。
- 确认失败报告不会暴露 local-only KEGG 原文和敏感路径。

任何一项未通过时，按本设计的拒绝规则缩小模块能力；不可用默认值、模糊实体匹配或外推参数满足 readiness。


先完成 HK→PFK 连续切片；若后续要求把 PK 放入同一模块，应沿下游逐个补入 aldolase、TPI、GAPDH、PGK、PGM、enolase 等反应、NAD/NADH 与 ATP/ADP 辅因子语义，并重新计算边界与 conservation certificate。也可把每个连续段保留成独立 pathway module，通过明确共享端口和缓冲闭合组装；不能为了展示三个“控制酶”而把不相连反应误画成连续 flux。观察层将来若有人类匹配组织的定量数据，应另起数据 readiness 评估，先核固定字节、许可、时间含义、校准/重复与参数可识别性，再由 G4 决定是否仍为 NO_GO。

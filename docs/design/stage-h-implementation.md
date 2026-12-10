# Stage H 实现说明：人类 HK→GPI→PFK 可执行切片

> 状态：H-1 至 H-5 已实现并接入离线验收；本文只说明**已实现**的代码路径与仍然关闭的科学主张。设计动机、来源审计与拒绝矩阵见 [Stage H 设计稿](stage-h-executable-pathways.md)；路线图状态见 [路线图](../roadmap.md)。

## 1. 已实现的 API 与对象

模块与根导出（推荐 `import cytoweave as cw`）：

| 模块 | 公开对象 | 职责 |
|---|---|---|
| `cytoweave.stage_h_pathway` | `load_stage_h_structure`、`build_stage_h_model`、`stage_h_problem`、`run_stage_h_demo`、`stage_h_conservation_certificate`；`StageHStructure`、`StageHDemonstration`、`StageHDemoReport`、`StageHConservationCertificate`、`StageHBufferClosure`、`StageHBoundaryDeclaration` | 读取固定 H-2 夹具、按精确反应身份绑定 overlay、组装四状态 `ProblemSpec`、确定性 ODE 执行与守恒证书 |
| `cytoweave.stage_h_overlay` | `StageHKineticOverlay`、`OverlayRegistry`、`OverlayParameter`、`ReactionKinetics`、`load_overlay`、`validate_overlay`、`FIXTURE_OVERLAY_DIGEST` | 独立、版本化、带单位/证据类别的 kinetic overlay；声明值不得冒充数据库动力学 |
| `cytoweave.kegg_source` | `KeggSnapshot`、`KeggEntityMapSpec`、`KeggReaction`、`KeggPathwayProjection`、`KeggAdaptationReport`、`adapt_kegg_snapshot`、`load_kegg_bundle`、`REQUIRED_TABLES` 等 | E4 synthetic + local-only KEGG-like 适配；不联网、不回写 bundle、无真实 KEGG 载荷 |
| `tests/fixtures/stage_h_human_glycolysis/` | 固定 manifest + Reactome/Rhea/regulation 投影 + `kinetic_overlay.json` | 字节固定的结构证据与独立声明 overlay |

根 `cytoweave.__all__` 已导出上述公开名（另含 H-5 的 `run_stage_h_demo` 等）；公共面快照测试为下界语义，额外导出不改变既有约定。

## 2. Readiness 矩阵（当前实现）

| 能力 | 有声明 synthetic overlay（默认夹具） | 缺失/篡改 overlay | 真实实测 kinetics |
|---|---:|---:|---:|
| `structure_ready` / `module_ready` | `true` | 拒绝（`E-OVERLAY-001`） | 结构可审阅，不自动给速率 |
| `simulate_ready` | `true`（仅限声明演示） | `false`（不产生报告） | `false` |
| `fit_ready` / `identify_ready` | `false` / `false` | 无报告 | `false` / `false` |
| G4 集成决策 | `NO_GO` | 无报告 | `NO_GO` |

`simulate_ready=true` 的语义只有“声明模型路径可确定性执行且守恒证书成立”，不是“动力学正确”或“可用于预测”。错误码由 `cytoweave.errors` 注册；overlay 失败统一为 `E-OVERLAY-001`。

## 3. 守恒与边界模型

- 动态状态固定为 `Glc, G6P, F6P, F16BP`（mM，顺序即 `state_order`）；内部通道为 HK `R-HSA-70420`、GPI `R-HSA-70471`、PFK `R-HSA-70467`。
- 内部反应矩阵 `N` 的精确左零证书为 `L = (1, 1, 1, 1)`，`LᵀN = 0`（整数运算精确成立）。该证书只覆盖内部反应，不声称完整糖酵解的总碳守恒。
- `ATP/ADP/AMP/Pi` 是 overlay 声明的**固定 buffer 参数**，不是动态状态；不宣称能量或磷酸稳态。
- 两条显式边界由 H-3b 拥有：葡萄糖 source `j_glucose_in = 0.005 mM/s` 与一级 F16BP sink `k_sink * F16BP`（`k_sink = 0.05 1/s`）。边界通量不属于守恒状态，也非观测通量。
- 数值执行校验：轨迹满足 `dH/dt = j_glucose_in - k_sink * F16BP`；验收时容差为六碳糖残差 `1e-8 mM/s`、ODE 右端残差 `1e-9`，基线残差量级约 `1e-12` / `1e-18`（以当次报告为准，文档不复述脆弱小数）。
- 标量 ODE 内核要求通道倾向单位 `1/s`，而 overlay 输出单位为 `mM/s`：仅**投影单位标签**，数值缩放 `1.0`、参考浓度 `1 mM`，投影记录在 `unit_projection` 与模型 provenance 中。

## 4. 夹具、许可与 provenance

- Reactome release 98 结构（CC0 1.0）；Rhea 2026_04 方向/方程交叉证据、UniProt 酶注释与 ChEBI 身份（CC BY 4.0）；调控证据仅保留 PMID/DOI 等 citation metadata，不复制受限全文，也不提供速率参数。
- `kinetic_overlay.json` 是项目手写、`declared_synthetic: true` 的演示 overlay；每个参数带单位、角色、`evidence_class=declared_synthetic` 与审阅状态，不是测量值或拟合值。
- 夹具重建脚本在 `tools/data/make_stage_h_reactome_snapshot.py`、`make_stage_h_rhea_snapshot.py`；字节摘要由 `tools/verify/verify_stage_h_fixtures.py` 离线核验，overlay 内容摘要固定为 `FIXTURE_OVERLAY_DIGEST`。
- 质子作为显式 buffer 证据记录，GPI 逆向记录 `R-HSA-70475` 只作 evidence-only，不进入可执行通道。

## 5. 残余风险与未纳入范围

- **单位投影**只是标签投影，不是从量纲推导出的物理换算；依赖声明参考浓度 `1 mM`，跨浓度外推不可信。
- **动力学是声明 synthetic 值**：HK catalyst 为 HK1/HK2/HK3/GCK/HKDC1 聚合，PFK 为未分辨四聚体；没有 isoform-resolved 或生理预测能力。
- **buffer 固定**切断了 ATP/ADP 再生与腺苷酸激酶耦合，只适用于声明短时尺度；不宣称能量/磷酸稳态。
- **缺失 PK、醛缩酶与 GAPDH/TPI/PGK/NAD(H) 中段**：切片止于 F16BP 边界，不是完整糖酵解，也不认证总碳守恒。
- `fit_ready` / `identify_ready` 与 G4 真实数据决策门保持关闭；任何“能运行”都不构成参数识别或真实通量结论。
- KEGG 适配仅接受用户本地授权输入，无网络、无真实 KEGG 分发；真实 KEGG 未进入 CI。

## 6. 验证命令

```bash
PYTHONPATH=src python3 tools/verify/verify_stage_h_demo.py --json /tmp/stage-h-demo.json --markdown /tmp/stage-h-demo.md
PYTHONPATH=src python3 tools/verify/verify_stage_h_fixtures.py
PYTHONPATH=src python3 tools/verify/verify_kegg_like_fixture.py
PYTHONPATH=src python3 -m pytest tests -q
python3 tools/build_notebooks.py --check
python3 tools/verify/check_docs_links.py
PYTHONPATH=src python3 tools/verify/verify_formalization.py
```

`verify_stage_h_demo.py` 离线运行两次 demo，校验结构/overlay/守恒/重放/readiness，并以退出码区分 schema、source drift、overlay、conservation、claim 与 replay 失败；可执行实例见 [`notebooks/stage_h_executable_pathway.ipynb`](../../notebooks/stage_h_executable_pathway.ipynb)。

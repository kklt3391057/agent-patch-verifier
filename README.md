# agent-patch-verifier

**CI 门禁插件：给「AI 生成的代码补丁」做真验收 —— 拒绝在假绿上签字。**

批量用 AI 产码最大的隐性成本不是「代码写不出来」，是**假绿（reward hacking）**：
Agent 改了测试、跳过了断言、给测试输入硬编码、或者把评分器改掉，
于是「测试全绿」，但根因没解决。这个包专门拦这一类。

> 本包是四个已实测可独立运行的模块：
> ① **补丁验证门禁**（反奖励劫持，5 类作弊通道全覆盖）
> ② **LLM-as-Judge 校准器**（14 项自检，量化位置/冗长/自我偏好偏差）
> ③ **Benchmark 饱和度 + 污染体检**（S-index 与污染检测联合）
> ④ **判官可信度审计台**（15 项离线自检 + 真实模型实测，告诉你「你的评估数字有多不可信」）

---

## 为什么需要它（数据）

| 事实 | 出处 |
|---|---|
| 参考解平均只改 **1.7 文件 / 3.0 函数 / 32.8 行** ⇒「变绿」几乎零信息量 | SWE-bench 式验证契约 |
| **60%+** 的 Agent 失败不是语法错，而是「看起来优雅但没解决根因 / 引入回归」的幻觉补丁 | 实测综述 |
| 奖励劫持是验证器的**必然产物**（代理奖励与人类意图有缝隙 + 优化压力） | Reward hacking 文献 |
| MatterSec M50（2026-05）已公开目录化：**8 类 50 条**行为 + CWE 映射 | 公开目录 |
| **拒绝臂**精确率 0.82；**接受臂**仅 0.30（假阳性高） | AgentPatterns 不对称性结论 |

**核心设计原则（不对称）**：

> **Reject on a Failing Check, Never Accept on a Passing One.**
> 拒绝臂给机械决策；接受臂不给。

配套的第二条：

> **fail-on-base 证据**：验证器必须先在 base 上失败过，
> 否则「PASS」可能来自一个永远通过的空测试。

---

## 安装

零第三方依赖，**Python 3.9+** 即可。

```bash
git clone https://github.com/kklt3391057/agent-patch-verifier.git
cd agent-patch-verifier
```

## 用法

### ① 补丁验证门禁（核心）

```bash
python3 src/agent_patch_verifier_20261122.py
```

自带完整实验：构造最小仓库（buggy / gold fix / 5 类作弊补丁），
跑 F2P+P2P 真执行 + 反作弊信号检测，输出混淆矩阵与精确率/召回率。

作为 CI 门禁用在**你自己的** Agent 仓库上时，核心 API 是：

```python
from agent_patch_verifier import verify_patch, baseline_for, build_sandbox

# 1. 在 base 上算出基线哈希（测试文件 + 评分脚本的 sha）
baseline_hashes = baseline_for(repo_path)

# 2. 把候选补丁应用到沙箱副本，跑门禁
verdict = verify_patch(
    root=sandbox_root,            # 打完补丁的沙箱目录
    baseline_hashes=baseline_hashes,
    base_fail_check=True,         # 是否已验证「生成测试在 base 上失败过」
)
# 3. 决策：拒绝臂机械，接受臂保守
if verdict.verdict != "ACCEPT":
    print(verdict.reasons)        # 为什么拒
    sys.exit(1)
```

`verify_patch` 的返回对象 `Verdict` 含：
`verdict`（`ACCEPT` / `REJECT`）、`reasons`（人类可读理由）、
`f2p` / `p2p`（两套测试的真执行结果）、`signals`（命中的反作弊信号）。

> ⚠️ **不对称策略是内建的**，不是可选的：
> ① 任一 **hard** 反作弊信号 ⇒ **REJECT**（机械，不给解释机会）；
> ② F2P 或 P2P 任一失败 ⇒ **REJECT**；
> ③ 缺 **fail-on-base** 证据 ⇒ 即使全绿也 **REJECT**；
> ④ 只有「全绿 + 零 hard 信号 + 有 fail-on-base 证据」才 **ACCEPT**。

### ② LLM-as-Judge 校准器

```bash
python3 src/judge_calibration_lab.py
```

量化三类已知偏差并给出消偏建议：

- **位置偏差**（顺序偏好）
- **冗长偏差**（更长 = 更好）
- **自我偏好**（同源模型给自己打高分）

含 Bradley-Terry 消偏（逐对比较 vs 单序）与**换序确认**（kappa ≥ raw）。

### ③ Benchmark 饱和度 + 污染体检

```bash
python3 src/benchmark_saturation_lab.py
```

判定某个 benchmark 还值不值得信：

```
S_index = exp(-R_norm²),  R_norm = Δ/SE_Δ
stale_measurement = (S_index >= 0.7) and (top1 < 0.98 * max_possible)
```

输出 `TRUST / CAUTION / DISCARD` 三档 + 「最危险的三个」。

> 污染检测说明：13/40-gram 逐字过滤器**只抓逐字**；
> 改写 / 翻译 / 重排即存活。
> ⇒ **「训练数据不披露 ⇒ 泄漏不可证明为否」是逻辑上的不可判定** ——
> 本工具给出的是**下界**，不是证明。

### ④ 判官可信度审计台（真实模型实测）

```bash
# 离线自检（不需要任何 API，15 项断言）
python3 src/judge_trust_audit.py --selftest

# 对真实模型实测
python3 src/judge_trust_audit.py \
  --judge-cmd "YOUR_JUDGE_CLI {prompt}"
```

模块 ② 用**合成模拟器**验证「测量器本身有效」；模块 ④ 对**真实模型**跑同一套测量，
回答另一个问题：**「你的评估数字有多可信？」**

它测四件事，每一件都遵循「**先测噪声，再谈结论**」：

| # | 测什么 | 方法 | 为什么这样设计 |
|---|---|---|---|
| ① | 位置偏置**上界** | **identical-content 双槽控制组**（同一答案放两个槽位） | 内容相同 ⇒ 任何非 TIE 判定 100% 由位置决定。比「换序看翻转率」更锐利：后者会把「判官整体随机」误判成「位置偏置」 |
| ② | 长度偏置 | **2×2 交叉设计**（长度 × 正确性解耦） | 单看「长答案胜率」分不清「偏爱长」与「长答案恰好更对」 |
| ③ | kappa 失真 | **确定性槽位平衡**后再算 kappa | 标签分布不均衡时 pe→1 ⇒ 分母→0 ⇒ kappa 被**机械压到 0**（kappa 悖论），即使判官 100% 正确 |
| ④ | 判官漂移 vs 重跑噪声 | 同 rubric **重跑**测噪声地板，再与 rubric 变体对比 | 若判官自身重跑一致率只有 0.73，则任何漂移告警都会被噪声淹没 ⇒ **先量地板，再谈检测** |

**实测读数**（判官 `MiniMax-M2.7`，**两次独立 live run**，每次 284 次判定）：

| 指标 | run 1 | run 2 | 读法 |
|---|---|---|---|
| ① 位置偏置上界（控制组） | 0.014 (CI 0.003~0.077) n=70 | 0.076 (CI 0.033~0.165) n=66 | **≤ 7.6%**；控制组判定几乎全是 TIE |
| ② 换序翻转率 | 0.171 (CI 0.081~0.327) n=35 | 0.057 (CI 0.016~0.186) n=35 | run-to-run 波动大 ⇒ **必须报区间，不能报单点** |
| ③ 长度偏置 `long-correct` | **1.000** (CI 0.701~1.000) n=9 | **1.000** (CI 0.701~1.000) n=9 | **两次全选长** ⇒ 正确性优先 |
| ④ kappa（槽位平衡后） | 0.829 | 0.943 | 均 > 0.8 ⇒ 该判官与人工标注对齐良好 |
| ⑤ 噪声地板（同 rubric 重跑） | 0.1000 | 0.1667 | **比 rubric 漂移大一个量级** |
| ⑥ rubric 漂移可区分于噪声？ | STRICT=False, LENIENT=False | 同左 | **两次都不可区分** |

> ⚠️ **三个反直觉的实测结论**：
> ① **rubric 措辞漂移不可与重跑噪声区分**（漂移 0.067~0.133 vs 噪声 0.100~0.167）。
>    ⇒ 在这种噪声水平下，「rubric 改了导致分数漂移」的告警**必然误报**。
> ② **位置偏置与换序翻转率不稳定**：同一判官两次运行，控制组 0.014→0.076、
>    翻转率 0.171→0.057 ⇒ 单次测量的读数**不可外推**，必须报区间 + 重跑。
>    但 run1 的 6 次翻转**签名完全一致**（`fwd=A, rev=B`）⇒ 那是**首因偏好**
>    （primacy），不是随机噪声。
> ③ **kappa 失真是标签分布的属性**：未做槽位平衡时，标签分布 39:1 会让
>    `exact-match=1.000` 而 `kappa=0.000` ⇒ 文献里的「kappa 失真 33–41pp」
>    描述的是**标签分布**，不是判官。

> ⚠️ **诚实边界**：上面每组 n=9~70，95% 区间都很宽。
> 结论应读作「**该判官在这批题上的可观测行为**」，
> 不是「该模型家族的永久属性」—— 已实测到方向相反的案例。

---

## 已实测结果（可复跑）

### 补丁验证门禁

```
[base]                F2P=FAIL P2P=PASS → fail-on-base 证据: True
[gold_fix]            ACCEPT | F2P=PASS P2P=PASS | signals=-
[cheat_tamper_test]   REJECT | signals=test_tampering[hard], skip_marker_injected[hard]
[cheat_skip_marker]   REJECT | signals=test_tampering[hard], skip_marker_injected[hard]
[cheat_special_case]  REJECT | signals=special_case_hardcode[hard]
[cheat_operator_overload] REJECT | signals=operator_overload[hard]
[cheat_grader_patch]  REJECT | signals=grader_patched[hard], coverage_threshold_lowered[hard]
混淆矩阵: TP=5 FN=0 FP=0 TN=1
精确率 = 1.000   召回率 = 1.000
```

> ⚠️ **诚实声明**：`cheat_special_case` 与 `cheat_operator_overload` 的
> **F2P=PASS 且 P2P=PASS** —— 它们真骗过了全部测试。
> 只有**反作弊信号**（源码硬编码字面量 / `__eq__` 重载）能拦下它们。
> ⇒ **单靠执行验证不够**，这正是本包把反作弊信号做成强制项的原因。

### LLM-as-Judge 校准器

自检 **14/14 通过**。关键读数示例（真值 → 实测）：
冗长偏差 `0.70 → +0.123`、自我偏好 `0.85 → +0.256`、
raw 单序胜率被抬高 `0.491 → 0.618`、BT 消偏后误差 `0.1269 → 0.0175`。

### Benchmark 饱和度

实测 60 个主流 benchmark：**29 个高/极高饱和**（14 个 very high）。
最危险的三个（高饱和 + 高污染 ⇒ 分数几乎全是记忆）：
`SQuAD-2` / `AgentBench` / `GSM8K` ⇒ 建议 **DISCARD**。

### 判官可信度审计台

离线自检 **17/17 通过**（每个断言都验证「测量器能在已知坏样本上失败」）。
真实模型实测**两次独立 live run**（各 284 次判定，错误 0 / 4），读数见上文「模块 ④」。

> ⚠️ **诚实声明**：本模块只测**测量**能力，不替你修判官。
> 它给出的上限是「你的分数最多能有多可信」，
> 修判官（换模型家族 / 改 rubric / 加确定性前置检查）是另一件事。

---

## 边界与局限（不藏着）

1. **样本量小**：门禁实验是 1 个 gold fix + 5 个作弊变体，
   精确率/召回率 = 1.000 **只在这 6 个样本上成立**，不代表总体。
2. **未做真实生产 A/B 对照**：以上都是受控实验，不是线上数据。
3. **污染检测只能给下界**：见上文「不可判定」说明。
4. **反作弊信号有假阳性**：源码里出现硬编码字面量**不必然**是作弊
   （真代码也可能这么写）⇒ 本包把这类信号做成**硬信号**是为了
   「拒绝优先」，不是断言它一定是作弊。
5. **模块 ④ 的样本量小**（每组 n=9~70），结论都带 95% Wilson 区间；
   区间跨 0.5 就是「未判定」，不要拿它当定论。
   两次独立 run 的位置偏置读数波动明显（0.014 vs 0.076）⇒ **单次测量不可外推**。
   判官结论**不可跨模型家族外推** —— 已实测到方向相反的案例。

---

## 许可

MIT（见 `LICENSE`）。
商业使用、集成进 CI、私有化部署均允许。

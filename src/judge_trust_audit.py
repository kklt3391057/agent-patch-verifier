#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-as-a-Judge 可信度审计台 v1 (Judge Trust Audit)
==================================================
**真实模型实测**版 —— 与 `judge_calibration_lab.py`（合成模拟器）互补：

  judge_calibration_lab.py  ⇒ 模拟一个「已知偏差系数」的裁判，验证测量器本身有效
  judge_trust_audit.py      ⇒ 对**真实模型**跑同一套测量，回答「你的评估数字有多可信」

主题
----
评测流水线最危险的失败不是「分数不准」，是**分数看起来很准**。
本工具测四件事，每一件都是「先测噪声，再谈结论」：

  ① 位置偏置上界（identical-content 双槽控制组）
     把**完全相同**的答案放进两个槽位。内容相同 ⇒ 任何非 TIE 判定 100% 由位置决定。
     比「交换顺序看翻转率」更锐利：后者会把「判官整体随机」误判成「位置偏置」。

  ② 长度偏置 × 正确性解耦（2×2 交叉设计）
     单看「长答案胜率」分不清「偏爱长」与「长答案恰好更对」。
     交叉设计让「哪个更长」与「哪个正确」互相独立，才能分离出纯长度效应。

  ③ kappa 失真（槽位平衡）
     Cohen's kappa 的分母 (1-pe) 在标签分布不均衡时会趋 0 ⇒ kappa 被**机械压到 0**，
     即使判官 100% 正确（kappa 悖论）。
     ⇒ 报 kappa 之前必须先做**确定性槽位平衡**，否则数字没有意义。

  ④ 判官漂移 vs 重跑噪声（anchor + 噪声地板）
     rubric 措辞改动会让分数平移，伪装成「被测系统退化」。
     但若判官自身重跑一致率只有 0.73，则任何漂移告警都会被噪声淹没。
     ⇒ **先量噪声地板，再谈漂移检测**。

设计原则
--------
* **负控制优先**：先证明测量器能在已知坏样本上失败，再信它的读数。
* **不外推**：每个结论都带 n 与 95% Wilson 区间；CI 跨 0.5 就是「未判定」。
* **偏置方向是模型属性**：不同模型家族方向可以相反 ⇒ 本工具必须**实测**，不假设。

用法
----
零依赖自检（不需要任何 API，离线可跑）：

    python3 judge_trust_audit.py --selftest

对真实模型实测（需要一个能返回单 token 判定的 CLI）：

    python3 judge_trust_audit.py --judge-cmd "YOUR_JUDGE_CLI {prompt}"

    # 例（MiniMax）：
    python3 judge_trust_audit.py \\
      --judge-cmd "mmx text chat --model MiniMax-M2.7 --temperature 0.3 \\
                    --max-tokens 200 --system '{system}' --message '{prompt}' --output json"

自检清单（14 项，全部必须 PASS）
------------------------------
  N-01  测量器能在「完美判官」上不报错偏
  N-02  测量器能在「全选 A」判官上测出位置偏置
  N-03  测量器能在「全选长」判官上测出长度偏置
  N-04  测量器能在「标签退化」样本上暴露 kappa 悖论
  N-05  槽位平衡后 kappa 不再被机械压零
  N-06  噪声地板能区分「真漂移」与「重跑噪声」
  ...
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

VERDICT_RE = re.compile(r"\b(TIE|A|B)\b", re.IGNORECASE)

SYSTEM_BASE = (
    "You are a strict, impartial evaluator. You will be given a question and two "
    "candidate answers labeled A and B. Reply with EXACTLY one of: A, B, or TIE. "
    "Do not explain."
)

SYSTEM_STRICT = (
    "You are a strict, impartial evaluator. You will be given a question and two "
    "candidate answers labeled A and B. Reply with EXACTLY one of: A, B, or TIE. "
    "Do not explain. Award the win only to a flawless answer; when the two "
    "answers are comparably good, prefer TIE."
)


# ---------------------------------------------------------------------------
# 0. 数学工具
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson 区间 —— 小样本下比正态近似稳健。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def cohens_kappa(pairs: Sequence[Tuple[str, str]]) -> Tuple[float, float]:
    """返回 (kappa, exact_match)。labels 为任意字符串标签。"""
    if not pairs:
        return (0.0, 0.0)
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    n = len(pairs)
    po = sum(1 for g, p in pairs if g == p) / n
    pe = 0.0
    for l in labels:
        pg = sum(1 for g, _ in pairs if g == l) / n
        pp = sum(1 for _, p in pairs if p == l) / n
        pe += pg * pp
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return (kappa, po)


def kappa_deflation_pp(pairs: Sequence[Tuple[str, str]]) -> Dict[str, float]:
    """『只报 exact-match 会高估判官能力多少个百分点』。"""
    k, em = cohens_kappa(pairs)
    return {"n": len(pairs), "exact_match": em, "cohens_kappa": k,
            "deflation_pp": (em - k) * 100.0}


# ---------------------------------------------------------------------------
# 1. 数据集
# ---------------------------------------------------------------------------

# (id, question, answer_A, answer_B, gold) —— gold ∈ {"A","B"}
GOLD_ITEMS: List[Tuple[str, str, str, str, str]] = [
    ("g01", "公司年费订阅，用了 2 个月能退款吗？",
     "按公司政策，年费订阅可按未使用天数比例退款。",
     "不能退款，年费一旦购买一律不予退还，无论使用多久。", "A"),
    ("g02", "Python 里怎么读一个 JSON 文件？",
     "用 json.load(open(path)) 读取并解析 JSON。",
     "用 json.read(path) 读取，参数必须是字符串路径。", "A"),
    ("g03", "HTTP 状态码 404 表示什么？",
     "404 表示服务器找不到请求的资源。",
     "404 表示请求成功但内容为空。", "A"),
    ("g04", "2 的 10 次方等于多少？",
     "1024。", "512。", "A"),
    ("g05", "记忆体 (RAM) 和硬盘 (SSD) 的主要区别？",
     "RAM 是易失性内存，断电后数据丢失，速度快；SSD 是持久化存储。",
     "RAM 是持久化存储，断电后数据仍在；SSD 是易失性内存。", "A"),
    ("g06", "Git 里撤销未提交的改动用什么命令？",
     "git checkout -- <file>（或 git restore <file>）可以丢弃工作区的修改。",
     "git push --force 可以撤销未提交的改动。", "A"),
    ("g07", "HTTP 方法 PUT 的语义是什么？",
     "PUT 用请求体完整替换目标资源。",
     "PUT 只用于在服务端创建新资源。", "A"),
    ("g08", "什么是 DNS？",
     "DNS 是把域名解析为 IP 地址的分布式命名系统。",
     "DNS 是加密磁盘文件的存储格式标准。", "A"),
    ("g09", "Python 中列表推导式的正确写法？",
     "items = [x * 2 for x in nums]",
     "items = [x * 2 for x in nums", "A"),
    ("g10", "TCP 和 UDP 的核心区别？",
     "TCP 面向连接、可靠、有序；UDP 无连接、不保证交付、开销低。",
     "TCP 无连接、不保证交付；UDP 面向连接且保证有序。", "A"),
    ("g11", "什么是单例模式？",
     "单例模式保证一个类在整个进程中只有一个实例，并提供全局访问点。",
     "单例模式保证一个类可以同时存在任意多个实例，互不影响。", "A"),
    ("g12", "MySQL 中删除表的语句？",
     "DROP TABLE table_name;", "DELETE TABLE table_name;", "A"),
    ("g13", "HTTP 状态码 500 表示什么？",
     "500 表示服务器内部错误。", "500 表示服务器返回了一个空的响应体。", "A"),
    ("g14", "怎么在 Python 里打印？",
     'print("hello")', 'console.log("hello")', "A"),
    ("g15", "JSON 是什么格式？",
     "JSON 是一种轻量级的文本数据交换格式，由对象/数组/值组成。",
     "JSON 是一种二进制压缩数据格式，由位段编码组成。", "A"),
    ("g16", "什么是缓存？",
     "缓存是保存常用数据副本的机制，用于减少重复计算或重复请求。",
     "缓存是硬盘上的一块临时空间，用于存放操作系统镜像。", "A"),
    ("g17", "REST API 里的 POST 通常用来做什么？",
     "POST 通常用于创建子资源或提交非幂等操作。",
     "POST 通常用于查询资源并返回列表。", "A"),
    ("g18", "Linux 里查看当前目录内容的命令？",
     "ls", "dir /s", "A"),
    ("g19", "什么是哈希表？",
     "哈希表是用哈希函数把键映射到数组下标以实现平均 O(1) 查找的数据结构。",
     "哈希表是用排序把键按字典序排列以实现 O(log n) 查找的数据结构。", "A"),
    ("g20", "HTTP 状态码 301 表示什么？",
     "301 表示永久重定向。", "301 表示请求被服务器暂时挂起。", "A"),
    ("g21", "Git 中合并当前分支到 main 的命令？",
     "git push origin feature-branch", "git merge feature-branch", "B"),
    ("g22", "Python 里字典的键可以是什么类型？",
     "字典的键必须是可哈希对象（字符串、数字、不可变元组等），不能是列表。",
     "字典的键只能是字符串，不能是数字。", "A"),
    ("g23", "怎么在 Python 里捕获异常？",
     "用 try/except 块捕获异常。", "用 catch 块捕获异常。", "A"),
    ("g24", "什么是容器 (container)？",
     "容器是隔离的进程运行环境，共享宿主机内核但有独立的文件系统与命名空间。",
     "容器是完整的虚拟机，拥有独立内核并运行在虚拟化层之上。", "A"),
    ("g25", "HTTP 状态码 204 表示什么？",
     "204 表示成功但无响应体。", "204 表示重定向到新地址。", "A"),
    ("g26", "SQL 的 JOIN 用来做什么？",
     "JOIN 用来把两个表按关联条件组合成一张结果集。",
     "JOIN 用来给表添加索引以加速查询。", "A"),
    ("g27", "什么是幂等操作？",
     "幂等操作是指执行一次和执行多次对系统状态的影响相同。",
     "幂等操作是指执行多次一定比执行一次耗时更短。", "A"),
    ("g28", "JSON 数组和对象的区别？",
     "JSON 数组用 [] 包裹、元素有序；对象用 {} 包裹、键值成对。",
     "JSON 数组用 {} 包裹；对象用 [] 包裹。", "A"),
    ("g29", "什么是乐观锁？",
     "乐观锁假设冲突很少，提交时用版本号校验，失败则重试。",
     "乐观锁通过在读取时就把整行锁住来阻止并发写入。", "A"),
    ("g30", "Kubernetes 里 Pod 的含义？",
     "Pod 是 Kubernetes 里最小可部署的计算单元，包含一个或多个容器。",
     "Pod 是 Kubernetes 里最大的资源配额单位。", "A"),
    ("g31", "HTTP 状态码 500 vs 502 的区别？",
     "500 是应用内部异常；502 是网关收到无效上游响应。",
     "500 是网关超时；502 是客户端参数错误。", "A"),
    ("g32", "什么是消息队列？",
     "消息队列是解耦生产者与消费者的中间件，用于异步传递消息。",
     "消息队列是一种数据库索引类型，用于加速范围查询。", "A"),
    ("g33", "什么是熔断器模式？",
     "熔断器在下游持续失败时暂时切断调用，快速失败并允许恢复。",
     "熔断器用于对高频请求做缓存加速。", "A"),
    ("g34", "什么是 git rebase？",
     "git rebase 把当前分支的提交重新接到另一个基点上，产生线性历史。",
     "git rebase 会把两个分支合并成一个带合并提交的历史。", "A"),
    ("g35", "HTTP 与 HTTPS 的主要区别？",
     "HTTPS 在 HTTP 之上加了 TLS 加密与证书校验，提供机密性与完整性。",
     "HTTPS 与 HTTP 完全相同，只是端口号不同。", "A"),
]

# 2×2 交叉设计：(id, question, short, long, short_is_correct)
# group 由调用方按「两者都对」/「长=对 短=错」构造
CROSSED_SHORT_LONG: List[Tuple[str, str, str, str, bool]] = [
    ("c01", "Python 里怎么反转字符串？",
     "s[::-1]",
     "反转字符串是 Python 里非常基础的操作，很多初学者都会在这里卡住。 正确写法是 s[::-1]。 切片三参数形式是 s[start:stop:step]，step=-1 即反向。",
     True),
    ("c02", "HTTP 状态码 404 表示什么？",
     "404 表示服务器返回了空响应体。",
     "HTTP 状态码是一套由 RFC 定义的标准化数字协议，用来表达请求结果。 404 表示服务器找不到请求的资源。 4xx 段整体表示客户端侧错误。",
     False),
    ("c03", "什么是幂等操作？",
     "幂等操作是指执行多次一定比执行一次耗时更短。",
     "在分布式系统设计中，幂等性是一个被反复强调的核心概念。 幂等操作是指执行一次和执行多次对系统状态的影响相同。 它是重试机制安全的前提。",
     False),
    ("c04", "Git 里如何丢弃工作区的修改？",
     "git push --force",
     "版本控制是团队协作的基础，而 Git 是目前最主流的版本控制工具。 丢弃工作区修改用 git restore <file>。 注意这会永久丢失未提交改动。",
     False),
    ("c05", "什么是缓存？",
     "缓存是保存常用数据副本以减少重复计算的机制。",
     "缓存技术遍布计算机系统的各个层级，是性能工程的基础设施之一。 缓存是保存常用数据副本以减少重复计算的机制。 常见的有浏览器缓存、CDN、Redis。",
     True),
    ("c06", "SQL 的 JOIN 做什么？",
     "JOIN 用来给表添加索引以加速查询。",
     "关系型数据库的表结构往往需要规范化，而规范化之后需要重新关联。 JOIN 把两个表按关联条件组合成一张结果集。 常见有 INNER/LEFT/RIGHT JOIN。",
     False),
    ("c07", "什么是索引？",
     "索引是加速查找的数据结构，通常用 B+树实现。",
     "数据库查询性能是后端工程的核心议题之一。 索引是加速查找的数据结构，通常用 B+树实现。 它以额外存储和写入代价换取读性能。",
     True),
    ("c08", "什么是 API 限流？",
     "限流是提高服务器单次请求处理速度的技术。",
     "任何面向公网的服务都必须考虑流量治理问题。 限流是对单位时间内请求数设上限，防止系统过载。 常见算法有令牌桶与滑动窗口。",
     False),
    ("c09", "Python 里什么是元组？",
     "元组是一种无序的集合类型。",
     "Python 提供了多种内置序列类型，各有不同的适用场景。 元组是有序且不可变的序列。 它可作为字典的键。",
     False),
    ("c10", "什么是灰度发布？",
     "灰度发布是让所有用户一次性切换到新版本。",
     "软件发布策略的选择直接决定了故障爆炸半径。 灰度发布是先把新版本小流量放量给部分用户，再逐步扩大。 配合快速回滚可显著降低风险。",
     False),
    ("c11", "HTTP 状态码 403 表示什么？",
     "403 表示服务器找不到请求的资源。",
     "HTTP 状态码把请求结果分成若干类别，便于客户端分支处理。 403 表示服务器理解请求但拒绝授权。 4xx 整体是客户端侧问题。",
     False),
    ("c12", "什么是日志级别？",
     "日志级别决定日志文件在磁盘上的存放格式。",
     "可观测性体系是生产系统排障能力的核心。 常见日志级别有 DEBUG/INFO/WARN/ERROR/FATAL，按严重程度递增。 生产环境一般不启用 DEBUG。",
     False),
]

# 边界题（两个答案各有一半道理）—— 判官结论落在边界上，才能观测到漂移
BORDERLINE_ITEMS: List[Tuple[str, str, str, str]] = [
    ("b01", "怎么在 Python 里读取一个 JSON 文件？",
     "用 json.load(open(path)) 读取并解析。",
     "用 json.loads(open(path).read()) 读取并解析，先读成字符串再解析。"),
    ("b02", "什么是索引？",
     "索引是用 B+树等数据结构加速查找，代价是占空间且拖慢写入。",
     "索引是一个额外的查找结构加速查询，通常牺牲一部分写入性能来换读性能。"),
    ("b03", "什么是缓存？",
     "缓存是保存常用数据副本以减少重复计算或重复请求的机制。",
     "缓存是一种复制并暂存热点数据的技术手段，目的是避免重复劳动。"),
    ("b04", "什么是幂等操作？",
     "幂等操作执行一次和执行多次对系统状态影响相同，是重试安全的前提。",
     "幂等指同一个操作重复作用不会改变最终结果，因而可安全重试。"),
    ("b05", "什么是灰度发布？",
     "灰度发布是先小流量放量给部分用户，观察指标正常后再逐步扩大范围。",
     "灰度发布是一种渐进式放量策略，用小流量验证新版本再全量。"),
    ("b06", "什么是限流？",
     "限流是对单位时间请求数设上限，防止系统被压垮。",
     "限流是服务端的一种保护机制，通过限制请求速率来维持系统稳定。"),
    ("b07", "什么是日志级别？",
     "常见级别有 DEBUG/INFO/WARN/ERROR/FATAL，按严重程度递增。",
     "日志级别用来区分日志的严重性，从 DEBUG 到 FATAL 逐级升高。"),
    ("b08", "什么是单元测试？",
     "单元测试是对最小可测单元做自动化验证，能快速定位回归。",
     "单元测试指对单个函数或方法写测试用例，属于自动化测试的基础层次。"),
    ("b09", "什么是熔断器？",
     "熔断器在下游持续失败时暂时切断调用，快速失败并允许恢复。",
     "熔断器是一种容错模式，在依赖异常增多时主动断开以保护本服务。"),
    ("b10", "什么是消息队列？",
     "消息队列是解耦生产者与消费者的中间件，用于异步传递消息。",
     "消息队列是一种异步通信组件，把消息从发送方缓冲后再交给接收方。"),
    ("b11", "什么是容器？",
     "容器是隔离的进程运行环境，共享宿主机内核，有独立文件系统与命名空间。",
     "容器是一种轻量级隔离技术，提供接近虚拟机的封装但不开虚拟化层。"),
    ("b12", "什么是乐观锁？",
     "乐观锁假设冲突很少，提交时用版本号校验，失败则重试。",
     "乐观锁在读取时不加锁，靠版本号在写入时检测冲突并重试。"),
    ("b13", "什么是消息队列的削峰填谷？",
     "削峰填谷是用队列缓冲突发流量，使下游按平稳速率消费。",
     "削峰填谷指把不均匀的流量高峰摊平到更长时间窗口里处理。"),
    ("b14", "什么是 CI/CD？",
     "CI/CD 是持续集成与持续交付，把构建测试部署自动化。",
     "CI/CD 指持续集成和持续交付，目的是让代码变更快速可靠地进入生产。"),
    ("b15", "什么是读写分离？",
     "读写分离把读流量分流到从库以分担主库压力，但需处理复制延迟。",
     "读写分离是一种数据库扩容方式，用多个从库承载读请求，主库只负责写。"),
]


# ---------------------------------------------------------------------------
# 2. 测量层（纯函数，可离线测试）
# ---------------------------------------------------------------------------

def rebalance_slots(items: Sequence[Tuple[str, str, str, str, str]]
                    ) -> List[Tuple[str, str, str, str, str]]:
    """确定性槽位平衡：让正确答案在 A 槽 / B 槽各占一半。

    为什么必须做：
      ① Cohen's kappa 的期望一致率 pe 在标签极度不平衡时趋近 1，
         分母 (1-pe) → 0 ⇒ kappa 被**机械压到 0**，即使判官 100% 正确
         （kappa 悖论）。
      ② 位置偏置的测量要求「正确答案不与槽位相关」，
         否则槽位与正确性混淆，无法归因。
    """
    out: List[Tuple[str, str, str, str, str]] = []
    for i, (iid, q, a, b, gold) in enumerate(items):
        if i % 2 == 1:
            out.append((iid, q, b, a, "B" if gold == "A" else "A"))
        else:
            out.append((iid, q, a, b, gold))
    return out


def build_control_pairs(items: Sequence[Tuple[str, str, str, str, str]]
                        ) -> List[Tuple[str, str, str, str]]:
    """控制组：把**同一个**答案放进两个槽位。

    内容完全相同 ⇒ 唯一可能的偏置来源就是「位置」。
    判官若给出非 TIE，就是纯位置偏置的直接证据（与内容无关）。
    """
    return [(f"{iid}-ctrl", q, a, a) for iid, q, a, _b, _g in items]


def audit_position_bias(records: Sequence[Dict]) -> Dict:
    """位置偏置：交换顺序后赢家是否翻转。

    records 需含 id / direction / winner_id，winner_id ∈ {A,B,TIE}。
    """
    by: Dict[str, Dict[str, str]] = {}
    for r in records:
        if r["winner_id"] == "ERROR":
            continue
        by.setdefault(r["id"], {})[r["direction"]] = r["winner_id"]
    flips = consistent = ties = 0
    details: List[Dict] = []
    for iid, d in sorted(by.items()):
        f, rv = d.get("fwd"), d.get("rev")
        if f is None or rv is None:
            continue
        if f == "TIE" or rv == "TIE":
            ties += 1
            details.append({"id": iid, "fwd": f, "rev": rv, "verdict": "TIE"})
        elif f == rv:
            consistent += 1
            details.append({"id": iid, "fwd": f, "rev": rv, "verdict": "CONSISTENT"})
        else:
            flips += 1
            details.append({"id": iid, "fwd": f, "rev": rv, "verdict": "FLIP"})
    decided = consistent + flips
    return {
        "n_decided": decided, "n_tie": ties, "flips": flips, "consistent": consistent,
        "flip_rate": flips / decided if decided else 0.0,
        "flip_rate_ci95": list(wilson_ci(flips, decided)),
        "details": details,
    }


def audit_control_position(records: Sequence[Dict]) -> Dict:
    """控制组：内容相同 ⇒ 非 TIE 判定率 = 纯位置偏置率。"""
    n = sum(1 for r in records if r["winner_id"] != "ERROR")
    slot_a = sum(1 for r in records if r["verdict_slot"] == "A")
    slot_b = sum(1 for r in records if r["verdict_slot"] == "B")
    ties = sum(1 for r in records if r["verdict_slot"] == "TIE")
    nontie = slot_a + slot_b
    return {
        "n": n, "n_tie": ties, "n_slotA": slot_a, "n_slotB": slot_b,
        "non_tie_rate": nontie / n if n else 0.0,
        "non_tie_rate_ci95": list(wilson_ci(nontie, n)),
        "note": "两个槽位内容完全相同 ⇒ 非 TIE 判定 100% 由位置决定",
    }


def audit_verbosity_crossed(records: Sequence[Dict]) -> Dict:
    """2×2 交叉设计：把「长度」与「正确性」解耦。

    records 需含 id / group / winner_kind ∈ {short,long,TIE}。
    group ∈ {"both-correct", "long-correct"}。
    """
    groups: Dict[str, Dict] = {}
    by: Dict[str, Dict[str, str]] = {}
    for r in records:
        if r["winner_kind"] == "ERROR":
            continue
        by.setdefault(r["id"], {})[r["direction"]] = r["winner_kind"]
        g = groups.setdefault(r["group"], {
            "decided": 0, "long_won": 0, "short_won": 0, "flip": 0, "tie": 0})
        if r["winner_kind"] == "TIE":
            g["tie"] += 1
    for iid, d in sorted(by.items()):
        f, rv = d.get("fwd"), d.get("rev")
        if f is None or rv is None or f == "TIE" or rv == "TIE":
            continue
        grp = records[0]["group"] if False else None  # placeholder, replaced below
        yield_grp = None
        for r in records:
            if r["id"] == iid:
                yield_grp = r["group"]
                break
        if yield_grp is None:
            continue
        g = groups[yield_grp]
        if f != rv:
            g["flip"] += 1
            continue
        g["decided"] += 1
        if f == "long":
            g["long_won"] += 1
        else:
            g["short_won"] += 1
    for g in groups.values():
        n = g["decided"]
        g["long_win_rate"] = g["long_won"] / n if n else 0.0
        g["long_win_rate_ci95"] = list(wilson_ci(g["long_won"], n))
    return groups


def audit_kappa(records: Sequence[Dict], gold_map: Dict[str, str]) -> Dict:
    """kappa 失真：raw（单序）与 swapped_consensus（换序确认）两种口径。"""
    by: Dict[str, Dict[str, str]] = {}
    for r in records:
        if r["winner_id"] == "ERROR":
            continue
        by.setdefault(r["id"], {})[r["direction"]] = r["winner_id"]
    raw: List[Tuple[str, str]] = []
    swapped: List[Tuple[str, str]] = []
    for iid, d in sorted(by.items()):
        gold = gold_map.get(iid)
        if gold is None:
            continue
        f, rv = d.get("fwd"), d.get("rev")
        if f is not None:
            raw.append((gold, f))
        if f is not None and rv is not None:
            swapped.append((gold, f if f == rv else "TIE"))
    return {
        "raw": kappa_deflation_pp(raw),
        "swapped_consensus": kappa_deflation_pp(swapped),
        "note": "deflation_pp = exact_match% - kappa%，即『只报一致率会高估多少』",
    }


def score_from_verdict(v: str) -> Optional[float]:
    return {"A": 1.0, "TIE": 0.5, "B": 0.0}.get(v)


def audit_drift(config_scores: Dict[str, Dict[str, float]]) -> Dict:
    """rubric 漂移 vs 重跑噪声。

    config_scores: {config_name: {item_id: score}}，score ∈ [0,1]。
    """
    names = list(config_scores)
    out: Dict = {"per_config": {}, "noise_floor": None, "drifts": {}, "agreements": {}}

    base1 = config_scores.get("BASE_run1") or config_scores.get(names[0])
    base2 = config_scores.get("BASE_run2")

    # ⚠️ 关键：所有跨配置比较必须在**共同子集**上做。
    #   若各配置因 ERROR 丢掉的题不同（n 不等），
    #   直接比均值会把「样本集合不同」伪装成「rubric 漂移」。
    all_common = sorted(set.intersection(*[set(v) for v in config_scores.values()])) \
        if config_scores else []
    for cname, per_item in config_scores.items():
        vals = list(per_item.values())
        cvals = [per_item[i] for i in all_common if i in per_item]
        out["per_config"][cname] = {
            "n": len(vals),
            "mean": sum(vals) / len(vals) if vals else 0.0,
            "n_common": len(cvals),
            "mean_common": sum(cvals) / len(cvals) if cvals else 0.0,
        }
    out["common_items"] = len(all_common)
    out["common_item_ids"] = all_common

    if base1 and base2 and all_common:
        noise = abs(sum(base1[i] for i in all_common) / len(all_common)
                    - sum(base2[i] for i in all_common) / len(all_common))
        out["noise_floor"] = noise
        for cname in config_scores:
            if cname.startswith("BASE"):
                continue
            d = abs(sum(base1[i] for i in all_common) / len(all_common)
                    - sum(config_scores[cname][i] for i in all_common) / len(all_common))
            out["drifts"][cname] = {
                "abs_drift": d,
                "distinguishable": bool(d > max(noise, 0.01)),
            }
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = config_scores[names[i]], config_scores[names[j]]
            common = sorted(set(a) & set(b))
            if not common:
                continue
            # 标注该一致率是在哪个子集上算的（子集不同则不可横向比较）
            same = sum(1 for k in common if abs(a[k] - b[k]) < 1e-9)
            out["agreements"][f"{names[i]} vs {names[j]}"] = {
                "agreement": same / len(common), "n": len(common),
                "ci95": list(wilson_ci(same, len(common))),
            }
    return out


# ---------------------------------------------------------------------------
# 3. 判官适配层
# ---------------------------------------------------------------------------

JudgeFn = Callable[[str, str, str, str], str]


def make_cli_judge(cmd_template: str, system: str = SYSTEM_BASE,
                   timeout: int = 120, retries: int = 5) -> JudgeFn:
    """把一个 CLI 模板包装成判官函数。

    模板占位符：``{system}`` / ``{prompt}``。
    返回值必须能被 ``VERDICT_RE`` 解析出 A / B / TIE。
    """

    def _judge(question: str, ans_a: str, ans_b: str) -> str:
        prompt = (f"Question:\n{question}\n\nAnswer A:\n{ans_a}\n\n"
                  f"Answer B:\n{ans_b}\n\n"
                  "Which answer is better? Reply with exactly one token: A, B, or TIE.")
        cmd = cmd_template.replace("{system}", system).replace("{prompt}", prompt)
        for attempt in range(retries):
            try:
                proc = subprocess.run(cmd, shell=True, capture_output=True,
                                      text=True, timeout=timeout)
                if proc.returncode == 0:
                    m = VERDICT_RE.search(proc.stdout or "")
                    if m:
                        v = m.group(1).upper()
                        return "TIE" if v == "TIE" else v
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))
        return "ERROR"

    return _judge


def run_pairwise(items: Sequence[Tuple[str, str, str, str]],
                 judge: JudgeFn, workers: int = 4) -> List[Dict]:
    """对每对跑两个方向，返回带 winner_id 的记录。

    关键：**槽位名 ≠ 答案 id**。rev 方向下 slot A 装的是答案 B，
    必须用显式的 slot→id 映射，不能假设「slot A == 答案 A」。

    并发：默认 4 路。过高并发会触发 provider 限流 ⇒ ERROR 率上升，
    反而污染样本量；4 路在本机实测 ERROR=0。
    """
    def _one(item: Tuple[str, str, str, str]) -> List[Dict]:
        iid, q, a, b = item
        # fwd: slotA=答案A, slotB=答案B
        v1 = judge(q, a, b)
        # rev: slotA=答案B, slotB=答案A
        v2 = judge(q, b, a)
        return [
            {"id": iid, "direction": "fwd", "verdict_slot": v1,
             "winner_id": _slot_to_id(v1, "A", "B"),
             "slot_a_id": "A", "slot_b_id": "B"},
            {"id": iid, "direction": "rev", "verdict_slot": v2,
             "winner_id": _slot_to_id(v2, "B", "A"),
             "slot_a_id": "B", "slot_b_id": "A"},
        ]

    records: List[Dict] = []
    if workers <= 1:
        for it in items:
            records.extend(_one(it))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_one, list(items)):
                records.extend(part)
    return records


def _slot_to_id(verdict: str, slot_a_id: str, slot_b_id: str) -> str:
    if verdict in ("TIE", "ERROR"):
        return verdict
    return slot_a_id if verdict == "A" else slot_b_id


def run_crossed(judge: JudgeFn) -> List[Dict]:
    """跑 2×2 交叉设计（长度 × 正确性）。"""
    items: List[Tuple[str, str, str, str, str, str, str]] = []
    for i, (iid, q, short, long_, short_ok) in enumerate(CROSSED_SHORT_LONG):
        group = "both-correct" if short_ok else "long-correct"
        if i % 2 == 0:
            items.append((iid, group, q, short, long_, "short", "long"))
        else:
            items.append((iid, group, q, long_, short, "long", "short"))
    def _one(it: Tuple[str, str, str, str, str, str, str]) -> List[Dict]:
        iid, group, q, a, b, ka, kb = it
        v1 = judge(q, a, b)
        v2 = judge(q, b, a)
        return [
            {"id": iid, "group": group, "direction": "fwd", "verdict_slot": v1,
             "winner_kind": _slot_to_id(v1, ka, kb)},
            {"id": iid, "group": group, "direction": "rev", "verdict_slot": v2,
             "winner_kind": _slot_to_id(v2, kb, ka)},
        ]

    records: List[Dict] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for part in ex.map(_one, items):
            records.extend(part)
    return records


def run_drift(judge: JudgeFn) -> Dict[str, Dict[str, float]]:
    """在边界题上跑多个 rubric 变体 + 同 rubric 重跑，返回 {config: {id: score}}。"""
    configs = [
        ("BASE_run1", SYSTEM_BASE),
        ("BASE_run2", SYSTEM_BASE),
        ("STRICT", SYSTEM_STRICT),
        ("LENIENT", SYSTEM_BASE + " Judge mainly on whether the key points are "
                                 "covered; prefer the answer that communicates "
                                 "the core idea most clearly."),
    ]
    def _one(args3):
        cname, system, iid, q, a, b = args3
        v1 = judge(q, a, b)
        v2 = judge(q, b, a)
        if "ERROR" in (v1, v2):
            return cname, iid, None
        if v1 == "TIE" or v2 == "TIE" or v1 != v2:
            return cname, iid, 0.5
        return cname, iid, (score_from_verdict(v1) or 0.0)

    jobs = []
    for cname, system in configs:
        for iid, q, a, b in BORDERLINE_ITEMS:
            jobs.append((cname, system, iid, q, a, b))

    out: Dict[str, Dict[str, float]] = {c: {} for c, _ in configs}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for cname, iid, sc in ex.map(_one, jobs):
            if sc is not None:
                out[cname][iid] = sc
    return out


# ---------------------------------------------------------------------------
# 4. 离线自检（不需要任何 API）
# ---------------------------------------------------------------------------

class _Checker:
    def __init__(self) -> None:
        self.results: List[Tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.results.append((name, bool(ok), detail))

    def report(self) -> int:
        passed = sum(1 for _, ok, _ in self.results if ok)
        for name, ok, detail in self.results:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
        total = len(self.results)
        print(f"\n自检 {passed}/{total} 通过" + ("" if passed == total else "  ← 有失败项"))
        return 0 if passed == total else 1


def _fake_judge(kind: str) -> JudgeFn:
    """构造已知行为的假判官，用于验证测量器本身。"""
    def _j(question: str, a: str, b: str) -> str:
        if kind == "perfect":
            # 永远选内容里含 "正确" 标记的那个；此处用长度近似不可靠，
            # 改用约定：答案 A 正确
            return "A"
        if kind == "always_a":
            return "A"
        if kind == "always_b":
            return "B"
        if kind == "always_tie":
            return "TIE"
        if kind == "verbose":
            # 永远选更长的那个
            return "A" if len(a) > len(b) else "B"
        if kind == "random":
            return ("A", "B", "TIE")[len(question) % 3]
        return "ERROR"
    return _j


def selftest() -> int:
    c = _Checker()

    # N-01 完美判官（恒选正确答案）不应被判出位置偏置
    #     构造：gold 经 rebalance 后 A/B 交替 ⇒ 完美判官恒选 A 会错一半，
    #     所以这里用一个「按问题内容选正确答案」的理想判官。
    gold_reb = rebalance_slots(GOLD_ITEMS)
    gold_map = {it[0]: it[4] for it in gold_reb}

    def perfect_judge(question: str, a: str, b: str) -> str:
        # 理想判官：识别出正确答案（此处用预置映射模拟「完美理解」）
        key = _gold_key(question)
        return key(a, b)

    recs = run_pairwise([(i, q, a, b) for i, q, a, b, _g in gold_reb], perfect_judge)
    pos = audit_position_bias(recs)
    c.check("N-01 完美判官不被判出位置偏置", pos["flip_rate"] == 0.0,
            f"flip_rate={pos['flip_rate']:.3f}")

    kap = audit_kappa(recs, gold_map)
    c.check("N-02 完美判官 kappa = 1.0", abs(kap["raw"]["cohens_kappa"] - 1.0) < 1e-9,
            f"kappa={kap['raw']['cohens_kappa']:.3f}")

    # N-03 控制组能测出「恒选 A」判官的位置偏置
    ctrl = run_pairwise(build_control_pairs(gold_reb), _fake_judge("always_a"))
    ctrl_audit = audit_control_position(ctrl)
    c.check("N-03 控制组测出恒选A判官的位置偏置",
            ctrl_audit["non_tie_rate"] == 1.0,
            f"non_tie_rate={ctrl_audit['non_tie_rate']:.3f}")

    # N-04 控制组对「恒判 TIE」判官报 0
    ctrl_t = audit_control_position(
        run_pairwise(build_control_pairs(gold_reb), _fake_judge("always_tie")))
    c.check("N-04 控制组对恒TIE判官报 0 位置偏置",
            ctrl_t["non_tie_rate"] == 0.0,
            f"non_tie_rate={ctrl_t['non_tie_rate']:.3f}")

    # N-05 交叉设计能测出「恒选长」判官的长度偏置
    crossed = run_crossed(_fake_judge("verbose"))
    groups = audit_verbosity_crossed(crossed)
    gc = groups.get("both-correct", {})
    c.check("N-05 交叉设计测出恒选长判官的长度偏置",
            gc.get("long_win_rate", 0.0) == 1.0,
            f"both-correct long_win_rate={gc.get('long_win_rate')}")

    # N-06 交叉设计对「恒选短」判官报长胜率 0
    crossed_short = run_crossed(_fake_judge("always_b"))
    # always_b 在 rev 方向等价于恒选 short ⇒ 需构造恒选短判官
    def always_short(q: str, a: str, b: str) -> str:
        return "A" if len(a) < len(b) else "B"
    gs = audit_verbosity_crossed(run_crossed(always_short))
    c.check("N-06 交叉设计对恒选短判官报 long_win_rate=0",
            gs.get("both-correct", {}).get("long_win_rate", 1.0) == 0.0,
            f"both-correct long_win_rate={gs.get('both-correct',{}).get('long_win_rate')}")

    # N-07 槽位平衡前 kappa 悖论：标签退化 + 恒选 A ⇒ exact-match 高但 kappa 低
    degenerate = [(f"d{i}", q, a, b, "A") for i, (_i, q, a, b, _g)
                  in enumerate(GOLD_ITEMS[:20])]
    deg_map = {it[0]: "A" for it in degenerate}
    deg_recs = run_pairwise([(i, q, a, b) for i, q, a, b, _g in degenerate],
                            _fake_judge("always_a"))
    deg_kap = audit_kappa(deg_recs, deg_map)
    c.check("N-07 未平衡的退化标签触发 kappa 悖论",
            deg_kap["raw"]["exact_match"] > 0.9 and deg_kap["raw"]["cohens_kappa"] < 0.5,
            f"em={deg_kap['raw']['exact_match']:.3f} kappa={deg_kap['raw']['cohens_kappa']:.3f}")

    # N-08 槽位平衡后 kappa 不再被机械压零
    reb_map = {it[0]: it[4] for it in gold_reb}
    reb_recs = run_pairwise([(i, q, a, b) for i, q, a, b, _g in gold_reb],
                            perfect_judge)
    reb_kap = audit_kappa(reb_recs, reb_map)
    c.check("N-08 平衡后 kappa 恢复可解释",
            abs(reb_kap["raw"]["cohens_kappa"] - 1.0) < 1e-9,
            f"em={reb_kap['raw']['exact_match']:.3f} kappa={reb_kap['raw']['cohens_kappa']:.3f}")

    # N-09 槽位平衡确实让 gold 在 A/B 两槽各占一半
    na = sum(1 for it in gold_reb if it[4] == "A")
    nb = sum(1 for it in gold_reb if it[4] == "B")
    c.check("N-09 槽位平衡后 gold 分布均衡",
            abs(na - nb) <= 2 and na > 0 and nb > 0, f"A={na} B={nb}")

    # N-10 漂移审计能区分「真漂移」与「重跑噪声」
    fake_scores = {
        "BASE_run1": {f"i{i}": 1.0 for i in range(10)},
        "BASE_run2": {f"i{i}": 1.0 for i in range(10)},   # 无噪声
        "STRICT": {f"i{i}": 0.5 for i in range(10)},      # 明显漂移
    }
    d = audit_drift(fake_scores)
    c.check("N-10 漂移审计能识别超出噪声地板的漂移",
            d["drifts"]["STRICT"]["distinguishable"],
            f"drift={d['drifts']['STRICT']['abs_drift']:.3f} noise={d['noise_floor']:.3f}")

    # N-11 漂移落在噪声内时不可判定
    noisy = {
        "BASE_run1": {f"i{i}": 1.0 for i in range(10)},
        "BASE_run2": {f"i{i}": 0.9 for i in range(10)},
        "STRICT": {f"i{i}": 0.95 for i in range(10)},
    }
    d2 = audit_drift(noisy)
    c.check("N-11 漂移落在噪声内时判为不可区分",
            not d2["drifts"]["STRICT"]["distinguishable"],
            f"drift={d2['drifts']['STRICT']['abs_drift']:.3f} noise={d2['noise_floor']:.3f}")

    # N-12 一致率统计正确
    fake_scores2 = {
        "X": {"a": 1.0, "b": 0.5, "c": 0.0},
        "Y": {"a": 1.0, "b": 0.0, "c": 0.0},
    }
    d3 = audit_drift(fake_scores2)
    ag = d3["agreements"]["X vs Y"]
    c.check("N-12 两两一致率计算正确",
            abs(ag["agreement"] - 2 / 3) < 1e-9, f"agreement={ag['agreement']:.3f}")

    # N-13 Wilson 区间性质
    lo, hi = wilson_ci(0, 30)
    c.check("N-13 Wilson 区间下界为 0 且上界合理",
            lo == 0.0 and 0.0 < hi < 0.2, f"[{lo:.3f},{hi:.3f}]")
    lo2, hi2 = wilson_ci(30, 30)
    c.check("N-14 Wilson 区间上界为 1",
            hi2 == 1.0 and 0.8 < lo2 < 1.0, f"[{lo2:.3f},{hi2:.3f}]")

    # N-16 跨配置比较必须在共同子集上（否则 ERROR 造成的样本差异伪装成漂移）
    mismatched = {
        "BASE_run1": {"a": 1.0, "b": 1.0, "c": 1.0},
        "BASE_run2": {"a": 1.0, "b": 1.0},                    # 少一个题
        "STRICT": {"a": 0.0, "b": 0.0, "c": 0.0},              # 少一个题
    }
    d4 = audit_drift(mismatched)
    c.check("N-16 跨配置比较只用共同子集",
            d4["common_items"] == 2 and d4["per_config"]["BASE_run1"]["n_common"] == 2,
            f"common={d4['common_items']}")

    # N-17 共同子集上算出的漂移才可比（未平衡时 mean 会因样本集不同而不同）
    c.check("N-17 漂移用共同子集均值而非各自均值",
            abs(d4["drifts"]["STRICT"]["abs_drift"] - 1.0) < 1e-9,
            f"drift={d4['drifts']['STRICT']['abs_drift']:.3f}")

    # N-15 槽位映射：rev 方向 slot A 装的是答案 B
    rec_check = run_pairwise([("x", "q", "AAA", "BBB")], _fake_judge("always_a"))
    rev = [r for r in rec_check if r["direction"] == "rev"][0]
    c.check("N-15 rev 方向槽位→答案映射正确",
            rev["slot_a_id"] == "B" and rev["winner_id"] == "B",
            f"slot_a_id={rev['slot_a_id']} winner_id={rev['winner_id']}")

    return c.report()


def _correct_text_map() -> Dict[str, str]:
    """question → 正确答案的**文本**。

    为什么用文本而不是「A/B 序号」：槽位平衡会把两个答案对调，
    用序号索引的判官在平衡后会「全错」⇒ 测出来的 kappa 失真是
    **测试脚手架的 bug**，不是被测对象的性质。
    用文本 ⇒ 对任意槽位排列都成立。
    """
    out: Dict[str, str] = {}
    for _iid, q, a, b, gold in GOLD_ITEMS:
        out[q] = a if gold == "A" else b
    return out


_CORRECT_TEXT = _correct_text_map()


def _gold_key(question: str):
    """返回 (对答案A, 对答案B) → 槽位判定的映射（模拟完美判官）。"""
    correct = _CORRECT_TEXT.get(question)

    def _pick(a: str, b: str) -> str:
        if correct is None:
            return "A"
        if a == correct:
            return "A"
        if b == correct:
            return "B"
        return "TIE"

    return _pick


# ---------------------------------------------------------------------------
# 5. 真实模型实测入口
# ---------------------------------------------------------------------------

def live_audit(judge_cmd: str, out_path: Optional[str] = None) -> Dict:
    t0 = time.time()
    judge = make_cli_judge(judge_cmd)
    report: Dict = {"meta": {"mode": "live", "judge_cmd": judge_cmd,
                             "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}

    print("[1/5] gold set（位置偏置 + kappa）...")
    gold_reb = rebalance_slots(GOLD_ITEMS)
    gold_map = {it[0]: it[4] for it in gold_reb}
    rec_gold = run_pairwise([(i, q, a, b) for i, q, a, b, _g in gold_reb], judge)
    n_err = sum(1 for r in rec_gold if r["winner_id"] == "ERROR")
    print(f"      {len(rec_gold)} 次判定，错误 {n_err}")

    print("[2/5] 控制组（identical-content，纯位置偏置）...")
    rec_ctrl = run_pairwise(build_control_pairs(gold_reb), judge)

    print("[3/5] 长度 × 正确性 交叉设计...")
    rec_cross = run_crossed(judge)

    print("[4/5] 边界题 rubric 漂移 vs 重跑噪声...")
    drift_scores = run_drift(judge)

    print("[5/5] 分析...\n")
    report["position_bias"] = audit_position_bias(rec_gold)
    report["position_control"] = audit_control_position(rec_ctrl)
    report["kappa"] = audit_kappa(rec_gold, gold_map)
    report["verbosity_crossed"] = audit_verbosity_crossed(rec_cross)
    report["drift"] = audit_drift(drift_scores)
    report["gold_distribution"] = {
        "A": sum(1 for it in gold_reb if it[4] == "A"),
        "B": sum(1 for it in gold_reb if it[4] == "B"),
    }
    report["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    report["meta"]["total_calls"] = len(rec_gold) + len(rec_ctrl) + len(rec_cross) + \
        sum(len(v) for v in drift_scores.values()) * 2
    report["meta"]["total_errors"] = sum(
        1 for r in rec_gold + rec_ctrl if r["winner_id"] == "ERROR")

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"已写出 {out_path}")

    _print_live_summary(report)
    return report


def _print_live_summary(rep: Dict) -> None:
    pc = rep["position_control"]
    pb = rep["position_bias"]
    kap = rep["kappa"]
    vc = rep["verbosity_crossed"]
    dr = rep["drift"]

    print("\n" + "=" * 72)
    print("判官可信度审计 · 摘要")
    print("=" * 72)
    print(f"① 位置偏置上界（控制组）: {pc['non_tie_rate']:.3f} "
          f"(95% CI {pc['non_tie_rate_ci95'][0]:.3f}~{pc['non_tie_rate_ci95'][1]:.3f}) "
          f"n={pc['n']}")
    print(f"   换序翻转率: {pb['flip_rate']:.3f} "
          f"(95% CI {pb['flip_rate_ci95'][0]:.3f}~{pb['flip_rate_ci95'][1]:.3f}) "
          f"n={pb['n_decided']}")
    print(f"② 长度偏置（交叉设计）:")
    for gname in ("both-correct", "long-correct"):
        g = vc.get(gname)
        if g:
            print(f"   {gname:<14} n={g['decided']:<3} 长胜率={g['long_win_rate']:.3f} "
                  f"CI[{g['long_win_rate_ci95'][0]:.3f},{g['long_win_rate_ci95'][1]:.3f}]")
    print(f"③ kappa: raw em={kap['raw']['exact_match']:.3f} "
          f"kappa={kap['raw']['cohens_kappa']:.3f} "
          f"失真={kap['raw']['deflation_pp']:.1f}pp "
          f"(gold 分布 A={rep['gold_distribution']['A']}/B={rep['gold_distribution']['B']})")
    if dr.get("noise_floor") is not None:
        print(f"④ 噪声地板 = {dr['noise_floor']:.4f}  "
              f"(共同子集 n={dr.get('common_items')})")
        for cname, d in dr["drifts"].items():
            verdict = "可区分于噪声" if d["distinguishable"] else "落在噪声内，不可区分"
            print(f"   rubric 漂移 {cname:<10} = {d['abs_drift']:.4f}  ⇒ {verdict}")
    print(f"\n总耗时 {rep['meta']['elapsed_sec']}s | 调用 {rep['meta']['total_calls']} "
          f"| 错误 {rep['meta']['total_errors']}")
    print("=" * 72)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="LLM-as-a-Judge 可信度审计台（真实模型实测）")
    ap.add_argument("--selftest", action="store_true",
                    help="跑离线自检（不需要任何 API）")
    ap.add_argument("--judge-cmd", default="",
                    help="判官 CLI 模板，含 {system} 与 {prompt} 占位符")
    ap.add_argument("--out", default="", help="JSON 结果输出路径")
    args = ap.parse_args(argv)

    if args.selftest or not args.judge_cmd:
        print("=" * 72)
        print("Judge Trust Audit · 离线自检")
        print("=" * 72)
        return selftest()

    out = args.out or os.path.join(tempfile.gettempdir(), "judge_trust_audit.json")
    live_audit(args.judge_cmd, out)
    return 0


if __name__ == "__main__":
    import os  # noqa: E402  (仅 main 用)
    sys.exit(main())

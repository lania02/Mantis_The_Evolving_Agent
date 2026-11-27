# 设计说明：为什么这样拆

## 1. 一条原则：不重写 Matins 的脑

Matins 的价值不在"每天生成 4 个想法"，在**那本 append-only 的 `(idea, self_rank, your_rank, comment)` 账本**。任何重写都会让这本账作废。所以这次只加两层，全部通过"文件 + CLI"和原有系统接触：

| 层 | 放在哪 | 凭什么不侵入 |
|---|---|---|
| 腿 | `matins/roam.py` + DSH 技能 | 只写 `data/fish/` 下的 JSON/MD，不碰 `matins.db` |
| 嘴 | `matins/proactive.py` | 只读 `data/fish/`，发送走已有的 messaging provider |
| 脑 | 原来的 `pipeline.py` / `dig` | 一行没改 |

## 2. 为什么是"队列文件"，不是"headless 浏览器"

最直觉的做法是：cron 里跑 `dsh headless "去逛 X"`，让无头模式自己开浏览器。三个理由否掉它：

1. **登录态**。X / B站 / OpenReview 的私域页面要 Cookie。无头浏览器要么带一份复制的 Cookie（等于把凭据散落在磁盘上、且会过期），要么每次重新登录（风控立刻发现）。
2. **端口冲突**。`dsh-chrome-use` 的调试桥固定占 `18791`。桌面端已经占着它，再起一个 headless 宿主会 `BRIDGE_START_FAILED`。两个宿主抢一个浏览器扩展，本质上就不该同时存在。
3. **反爬**。无头特征 + 数据中心 IP + 高频 = 验证码。用你**本人正在用的 Chrome**、低频、只读，才是唯一不容易被判定为机器人的姿势。

所以做成了**交接单**：Python 写清单（谁、去哪、取什么、写回哪），DSH 用自己的会话去逛，写回结果。好处是两边可以分别升级、分别失败——DSH 没开，队列就等着；Python 挂了，清单还在。

代价是"逛街"那一步需要 DSH 开着。这恰好符合产品直觉：**鱼在你的时候才出门**。

### 数据契约

`queue/<id>.json`（Python 写）：

```json
{"id":"2026-11-04-openreview","place":"OpenReview 投稿列表","url":"https://...",
 "ask":"按评分排序取前 10 篇……","budget":{"max_items":8},
 "write_to":"<root>/data/fish/results/2026-11-04-openreview.json","created":"..."}
```

`results/<id>.json`（DSH 写）：

```json
{"id":"...","place":"...","fetched_at":"...","error":null,
 "items":[{"title":"","url":"","summary":"","why":"","tags":[]}]}
```

契约故意只要求 5 个字段。放宽字段 = 放宽质量，`why` 是唯一强制它"想过一遍"的字段——没有 `why` 的条目在笔记里会显得很空，写的人自己会发现。

## 3. 打分为什么是词法的

`fit_score` 只做 token 重叠 + 来源权重，故意不调 embedding：

- **可解释**：它把一条无关的东西排到前面时，你能一眼看出是哪个词撞上了，然后去改 `interest_seed.md`。
- **零成本零依赖**：一天 4 个源、几十条，不值得为排序付一次向量化调用。
- **真正的判断在下一步**：`notes_llm` 那一次调用才看全文，让它写"为什么和你有关"，写不出来就说明不相关。词法只负责**把候选从 40 条压到 10 条**，不负责最终判断。

这是"廉价召回 + 昂贵精排"的常规做法，只是把精排放在了写笔记那一步。

## 4. 打扰预算：把它当有限资源

`policy` 里那几个数字不是拍脑袋的，每个都对应一种失败：

| 参数 | 默认 | 防的是 |
|---|---|---|
| `max_per_day` | 3 | 推送疲劳。超过 3 条，人就开始滑过去不看 |
| `min_gap_minutes` | 90 | 连续轰炸。两条挨太近，第二条一定被忽略 |
| `quiet_start/end` | 23→8 | 深夜消息。一次就够毁掉信任 |
| `back_off_after_ignored` | 3 | 自说自话。三次不回＝他忙，不是没看见 |
| `max_followups` | 2 | 追问变催债 |
| `min_score` | 0.30 | 拿噪音换注意力 |

`register_reply` + `apply_backoff` 是这套东西的记忆：一次回复清零，连续沉默降频。**没有回复也是一种反馈**，只是强度低。

## 5. 和 Matins 已有的四个接缝（可选的下一步）

现在两条线是并行的：Matins 出日报，鱼出笔记和提问。想合得更紧，按收益排序：

1. **把 roam 注册成 retrieval 源**（收益最高）。`search_web.py` 的 `get_retrieval_searcher(name, cfg)` 是按名字分发的；加一个 `"fish"` 分支，把 `data/fish/items/<today>.jsonl` 读成 `{title,url,snippet}` 返回，再把 `fish` 加进 `retrieval.blend`。这样**逛到的东西会直接进当天的 4 个 slot**，而不是只在笔记里躺着。
2. **`dig` 吃笔记**。`matins dig N` 现在只用 web search；把当天笔记作为附加上下文塞进 briefing 的 prompt，深挖会更有"我们昨天聊过"的连续性。
3. **拒绝信号进 feedback log**。`proactive._soft_negative` 现在写 `taste_signals.jsonl`；把它转成 `capture.py` 认识的负反馈，`consolidate` 时就能学到"这个方向别再提"。
4. **consolidate 读 ping 历史**。哪类提问你回得快、哪类从不回，是比排序更真实的品味信号。

## 6. 全自动模式（可选，不推荐当默认）

如果你真的想让它无人值守地逛：

```powershell
dsh plugin --profile headless add dsh-chrome-use
dsh --profile headless "执行 research-fish-roam，把 data/fish/queue 跑掉"
```

前提：

- **同一时间只能有一个宿主持有扩展**。跑这条时把桌面端退掉，或者给 headless 单独配一个 Chrome profile。
- headless 宿主需要单独配对一次（配对码是每个宿主自己的）。
- 无头会话里模型看不到你的屏幕，页面判断会更笨；建议只在这种模式下跑"结构稳定的站点"（OpenReview、课题组主页），不要跑 X 时间线。

## 7. 失败模式与缓解

| 失败 | 表现 | 缓解 |
|---|---|---|
| **信息茧房** | 越推越像你已经喜欢的 | `places` 里强制留一个"故意不相干"的源；Matins 的 `orthogonal` slot 本来就是干这个的 |
| **Goodhart** | 它学会挑"容易显得相关"的，不是"真的重要" | `why` 必须写，且 `min_score` 别调太低；每周看一次笔记，删掉噪音源 |
| **幻觉引用** | 把摘要当全文，编数字 | persona 硬约束"没读全文就说没读"；`dig` 出来的东西才算深读 |
| **打扰疲劳** | 你开始不看 | 沉默会触发 backoff；连续两周点开率低就把 `max_per_day` 降到 1 |
| **平台风控** | 验证码、限流、封号 | 只读、低频、用本人会话；某站点连续失败两次就从 `places` 移除，别硬刚 |
| **凭据泄露** | —— | 本方案不存任何密码/Cookie，登录态留在 Chrome 自己的 profile 里 |

## 8. 为什么不做"自动发评论/自动私信"

因为那是拿你的身份在公开场合说话，一次翻车就是学术声誉问题。鱼只做两件事：**读**，以及**私聊你一个人**。这条线不要越。

# rag-lite

[English](README.md) | **简体中文**

**哪种检索器在你的语料上真正有效？30 秒内测出来，无需下载任何模型。**

![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![tests](https://img.shields.io/badge/tests-194%20passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![deps](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen)

![rag-lite evaluate --sweep](docs/screenshot.png)

`rag-lite` 把检索评测装置和一个小型检索库合二为一：从零实现的五个检索器
和四个分块器，四个排序指标外加延迟，一条命令得到一张排行榜，以及针对每个
BM25 分数的逐词项解释。

## 问题

每个搭建 RAG 流水线的人，都是在同一个岔路口上盲选：用 BM25 还是嵌入
（embedding），分块取 256 还是 1024 字符，要不要做混合检索。常见的回答是
“看情况”，然后就是一次谁也没有真正测量过的重写。

这种重写的代价很高。在一个小规模知识库上，仅仅把分块大小换一换，recall@5
就经常上下浮动十个百分点；而一个需要 GPU、需要下载模型、每次升级都要重建
索引的稠密检索器，在标识符密集的文本上仍然可能输给 Okapi BM25。另一方
面，如果没有一份金标查询集，也没有一套能把两次运行按同样方式打分的测试装
置，那么“我们换了个更好的模型”这句话就是无法证伪的——它听起来像是在变好，
但没有任何数字能证明这一点。

`rag-lite` 就是那套测试装置。它把检索器、分块器和指标一并给你，在完整的
参数网格上打印一张排行榜，并且对每一个排序结果逐词项地解释。所有环节都在
纯 Python 里离线运行：没有模型权重，没有网络调用，也没有采样。每个指标在
每次运行中都字节级一致——唯一会变化的是延迟那一列，而这一点在输出里已经标
注清楚。

## 它能做什么

- **五个检索器，全部从零编写。** Okapi BM25，`k1` 和 `b` 可调；带次线性
  词频的 TF-IDF 余弦；在自身的三元组索引上做字符三元组模糊匹配；
  `dense-lite`，一个带符号的哈希技巧加上随机化 SVD 投影（不用 numpy，也
  不加载任何权重）；以及用倒数排名融合或加权 min-max 融合的混合检索。
- **四个分块器。** 带重叠的固定字符窗口、按句子打包、按 markdown 标题切
  分小节，以及段落／句子／词的递归回退。
- **三个重排序器。** 用于提升多样性的 MMR、伪相关反馈式的查询扩展，以及
  词项邻近度加标题匹配的交叉编码器代理。
- **每种配置五个指标。** recall@k、precision@k、MRR、nDCG@k 和查询延迟
  （p50/p95），外加索引大小。
- **真正的参数扫描。** `--sweep` 会跑 4 个分块器 x 5 个检索器 x 3 个截断
  值 = 60 种配置，打印出一张排行榜，在示例语料上大约耗时 6 秒。
- **可解释性。** `why` 会打印每个查询词项对每个上榜分块的 BM25 加性贡
  献，其中包含词频、文档频率、IDF，以及每个词项在总分里的占比。
- **产物。** Markdown 排行榜、原始 JSON，以及一份可以离线打开的自包含
  HTML 报告：内联 CSS、内联 SVG 条形图，外加一段内联脚本，用来切换指标与
  截断值、对任意列排序、筛选配方；关闭 JavaScript 时，同一个页面仍然由静态
  HTML 完整渲染出来。
- **回归门禁。** `--baseline saved.json` 会把一次新的扫描与保存下来的扫描
  逐配置对比、打印差值，只要有任何配置的跌幅超过 `--max-drop` 就以 `1`
  退出。
- **一个库。** `from rag_lite import load_docs, run_sweep`——命令行
  （CLI）只是同一套 API 外面的一层薄壳。
- **把退出码当契约。** `0` 表示一切正常，`1` 表示质量门禁没过
  （`--fail-under`），`2` 表示用法错误。

## 安装

目前还没有发布到 PyPI，请从源码安装。运行需要 Python 3.10+，并且没有任何
运行时依赖。

```bash
git clone https://github.com/kele-tao/rag-lite
cd rag-lite
python -m pip install -e .
rag-lite --version
```

开发环境下的安装（只需要 `pytest` 和 `ruff`）：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

两个入口都能用：`rag-lite <command>` 和 `python -m rag_lite <command>`。

## 用法

### 1. 建索引并检索

```console
$ rag-lite build-index examples/docs.jsonl --chunk markdown --out .tmp-index
rag-lite build-index
  documents        58
  chunks           121
  vocabulary       996
  postings         2216
  avg chunk chars  181.0
  chunker          markdown (512/64)
  index file       .tmp-index/index.json  70633 bytes

indexed - try: rag-lite search "your question" --index .tmp-index
```

```console
$ rag-lite search "how do refunds work" --index .tmp-index --k 3
query: how do refunds work
retriever: bm25  |  0.1 ms  |  3 hits

 1. refund-window  score=4.4486  ##################
    [How to request a refund] Open Billing -> Invoices, select the invoice and press Request refund. The button only appears...
 2. product-roadmap  score=3.6380  ###############...
    [Visibility] The public roadmap shows committed, in-progress and shipped items with a quarterly horizon. It...
 3. refund-method  score=3.5776  ##############....
    [Original payment method] Refunds always return to the payment instrument that paid the invoice. A card payment is...
```

每个分数后面的条形是相对最高分画的，所以不用逐位去读小数，也能一眼看出分数
掉得有多陡。

每个检索器只差一个 flag：
`--retriever bm25|tfidf|fuzzy|dense-lite|hybrid`，后面还可以可选地接上
`--rerank mmr|prf|proximity`。换检索器、换重排序器都不需要改代码，只换这
一个参数。

### 2. 追问某个分块为什么排第一

```console
$ rag-lite why "refund window" --index .tmp-index --k 2
why: refund window
BM25 term contributions, k1=1.2 b=0.75  (score = sum of contributions)

1. refund-window  chunk=refund-window::1  score=6.8862
   [How to request a refund]
   term    tf  df  idf    contrib  share  share bar
   ------  --  --  -----  -------  -----  ------------------
   refund   4   7  2.789   4.4486  64.6%  ##################
   window   1   7  2.789   2.4376  35.4%  ##########........
   Open Billing -> Invoices, select the invoice and press Request refund. The button only appears ...

2. refund-window  chunk=refund-window::0  score=6.1024
   [Refund window]
   term    tf  df  idf    contrib  share  share bar
   ------  --  --  -----  -------  -----  ------------------
   refund   2   7  2.789   3.5776  58.6%  ##################
   window   1   7  2.789   2.5248  41.4%  #############.....
   A self-serve subscription can be refunded in full within 14 days of the charge date, as long ...
```

贡献一列精确加总起来，正好等于打印出的总分，这正是这套解释可信、而不只是
装饰的原因。

### 3. 跑参数扫描并读懂排行榜

```console
$ rag-lite evaluate examples/queries.jsonl --sweep
rag-lite evaluate  58 docs  |  40 queries  |  60 configurations  |  chunk 512/64

leaderboard  ndcg@10  -  top 12 of 20 recipes

#   chunker    retriever  k   recall  prec   mrr    ndcg   p50ms  rel bar
--  ---------  ---------  --  ------  -----  -----  -----  -----  ------------
 1  fixed      bm25       10   0.988  0.105  0.958  0.958   0.05  ############
 2  recursive  bm25       10   0.988  0.105  0.958  0.958   0.03  ############
 3  sentence   tfidf      10   0.988  0.105  0.944  0.947   0.03  #######.....
 4  recursive  tfidf      10   0.988  0.105  0.942  0.946   0.03  ######......
 5  fixed      tfidf      10   0.988  0.105  0.940  0.945   0.05  ######......
 6  markdown   bm25       10   0.975  0.103  0.946  0.944   0.04  ######......
 7  sentence   bm25       10   0.975  0.103  0.946  0.944   0.04  ######......
 8  markdown   tfidf      10   0.975  0.103  0.933  0.938   0.05  ###.........
 9  recursive  hybrid     10   1.000  0.107  0.922  0.935   0.57  ##..........
10  sentence   hybrid     10   1.000  0.107  0.922  0.935   0.56  #...........
11  recursive  fuzzy      10   0.988  0.105  0.917  0.932   4.02  ............
12  fixed      hybrid     10   1.000  0.107  0.918  0.932   0.65  ............
bars are scaled between the best and worst row shown; best value per column is marked; every number is printed.

best recipe at each cutoff
k   best recipe   recall  mrr    ndcg   p50ms
--  ------------  ------  -----  -----  -----
 1  fixed + bm25   0.900  0.925  0.925   0.05
 5  fixed + bm25   0.975  0.958  0.953   0.05
10  fixed + bm25   0.988  0.958  0.958   0.05

retriever mean nDCG  across 4 chunkers x 3 cutoffs
  bm25        0.9373  ##################
  tfidf       0.9252  ##################
  hybrid      0.9105  #################.
  fuzzy       0.8983  #################.
  dense-lite  0.8063  ###############...

spread: 13.1 mean nDCG points between best (bm25) and worst (dense-lite)

chunker x retriever  ndcg@10  -  rows are chunkers, columns are retrievers, best cell marked

chunker    bm25   tfidf  fuzzy  dense-lite  hybrid
---------  -----  -----  -----  ----------  ------
fixed      0.958  0.945  0.929       0.855   0.932
sentence   0.944  0.947  0.929       0.866   0.935
markdown   0.944  0.938  0.917       0.823   0.931
recursive  0.958  0.946  0.932       0.852   0.935
```

在带颜色的终端上，每一列的最优值与网格里最好的那一格会以加粗绿色打印，这
样即便投到投影仪上，胜出的配方也不会被淹没。`p50ms` 一列在两次运行之间、
不同机器之间会有几百分之一毫秒的浮动——这是输出里唯一不可复现的数字。指标
各列在任何地方都完全一致，因为它们是对固定语料做的普通浮点运算，并且对分
块 id 做了确定性的并列处理。

### 4. 输出成产物

```bash
rag-lite report examples/queries.jsonl --out docs/report.html
rag-lite evaluate examples/queries.jsonl --sweep --md docs/leaderboard.md \
    --json-out docs/sweep.json --fail-under 0.90
```

`--fail-under` 是给 CI 用的钩子：当最大截断值下的最佳配方得分低于阈值
时，它以 `1` 退出，于是分块或分词环节的回归会让构建失败，而不是等用户先
发现。

### 5. 用基线做回归门禁

保存一次扫描，此后每一次运行都要证明自己没有变差。下面这次运行真的把分块
大小从 512 改成了 128：

```console
$ rag-lite evaluate examples/queries.jsonl --sweep --json-out base.json
$ rag-lite evaluate examples/queries.jsonl --sweep --size 128 --baseline base.json
...
regression check  ndcg@10  |  20 matched configurations  |  tolerance -0.0100
  baseline: base.json

chunker    retriever   baseline  current  delta    verdict
---------  ----------  --------  -------  -------  ---------
recursive  dense-lite     0.852    0.782  -0.0705  regressed
sentence   dense-lite     0.866    0.810  -0.0564  regressed
fixed      dense-lite     0.855    0.804  -0.0509  regressed
recursive  tfidf          0.946    0.903  -0.0429  regressed
recursive  bm25           0.958    0.926  -0.0315  regressed
markdown   hybrid         0.931    0.904  -0.0267  regressed
recursive  hybrid         0.935    0.911  -0.0248  regressed
recursive  fuzzy          0.932    0.908  -0.0247  regressed
sentence   tfidf          0.947    0.923  -0.0246  regressed
fixed      hybrid         0.932    0.908  -0.0242  regressed
sentence   hybrid         0.935    0.913  -0.0219  regressed
markdown   dense-lite     0.823    0.803  -0.0200  regressed
  ... 8 more moved rows (--json carries every row)
  improved 1   regressed 15   unchanged 0
  note: baseline chunk size 512 != current 128
gate failed: 15 configuration(s) dropped by more than 0.0100
```

配置按 `(chunker, retriever, k)` 对齐；基线之后新增或消失的配方会被明确列
为新增或消失，而不是悄悄从对比里溜走；元信息不一致（文档数、查询数、分块
大小）会打印成一条提示。`--max-drop` 设定容差（默认 `0.01`），`--json` 把
整份对比放在 `baseline` 键下，门禁不过时退出码为 `1`。拿一个在别的 `--k`
下生成的基线来对比属于用法错误，不会被当成静默通过。

### 6. 交付一份报告

```bash
rag-lite report examples/queries.jsonl --out docs/report.html
```

报告是单个自包含的 HTML 文件：内联 CSS、内联 SVG、一段内联脚本，零网络请
求，因此可以从 U 盘在气隙（air-gapped）机器上打开。默认视图——指标卡片、
排行榜、热力矩阵、最佳配方条形图——是服务端渲染出来的，所以关掉
JavaScript 页面依旧完整；那段脚本则在同一批数字上切换指标与截断值、对任意
列排序、筛选配方。下面这张已提交的渲染图
[docs/report.png](docs/report.png)，就是对那个文件截图得到的。

![rag-lite HTML report](docs/report.png)

## 工作原理

```mermaid
flowchart LR
    A[docs.jsonl] --> B[chunker<br/>fixed / sentence /<br/>markdown / recursive]
    B --> C[analyzer<br/>lowercase, stopwords,<br/>light stemmer, CJK n-grams]
    C --> D[(inverted index<br/>postings + df + lengths)]
    D --> E{retriever}
    E -->|BM25| F[ranked chunks]
    E -->|TF-IDF cosine| F
    E -->|trigram fuzzy| F
    E -->|dense-lite projection| F
    E -->|hybrid RRF / weighted| F
    F --> G{reranker<br/>mmr / prf / proximity}
    G --> H[dedupe to documents]
    Q[queries.jsonl<br/>with gold ids] --> H
    H --> I[recall, precision,<br/>MRR, nDCG, p50/p95]
    I --> J[leaderboard<br/>markdown / json / html]
```

上面这张图把整条流水线画成了一条直线：文档（docs.jsonl）先经过分块器，再
经过分析器（小写化、去停用词、轻量词干化、CJK n-gram），写进一份倒排索
引；检索器在这份索引上打分，重排序器可选地重排候选，随后按文档去重、对金
标 id 计分，最后输出排行榜。

**一份索引，五个打分函数。** 索引只存三样东西：倒排记录
`(chunk, term frequency)`、文档频率，以及每个分块的 token 长度——这正是每
一种词法打分器都需要的全部信息。BM25 和 TF-IDF 用各自不同的公式读取同一
份倒排记录，这也是“四个分块器乘五个检索器”的扫描之所以便宜的原因：索引对
每个分块器只构建一次，之后被每一个检索器反复复用。

**检索发生在分块上，评测发生在文档上。** 金标 id 指的是文档，但文档在建
索引时会被切分成多个分块。评测时，一个文档拿到的是它表现最好的那个分块的
名次，同时同一文档的重复分块会被折叠掉，于是一篇啰嗦冗长的文档没法靠占满
排行榜的全部十个位置来取胜。这一点之所以写得这么直白，是因为另一种做
法——直接用文档 id 去给分块打分——会悄悄抬高长文档的召回率。

**每个分数都可以分解。** BM25 的分数是对查询词项的求和，所以工具能够打印
出每个词项对每个分块的确切贡献，而这些贡献加起来正好等于打印出的总分。
`dense-lite` 无法这样分解，这也是它在下面那张表格里默认垫底的诚实原因之
一：当它表现糟糕的时候，它没法告诉你为什么。

## 设计取舍

**1. 零依赖，包括那个“稠密”检索器。** 一个真正的稠密检索器，意味着要下载
模型、要引入分词器依赖、要装一份跟 GPU 匹配的环境，而且模型一变就得重建
索引。正是这些摩擦，让人干脆放弃测量——工具装不上，就不会有基线；没有基
线，就永远不知道该不该换。所以 `dense-lite` 换了一条路：先用哈希技巧（对
稀疏 token 空间做一次带符号的随机投影），再用带种子的高斯草图配合
Gram-Schmidt 拟合出的随机化 SVD 投影。它是一次名副其实的降维，而且在这个
语料上确实弱于 BM25——这是一个值得公开的结果，而不是一个该被藏起来的缺
陷。换成 numpy 会让它更快，但同时也会让这个工具更难安装，所以这个取舍被
记录在 [docs/ROADMAP.md](docs/ROADMAP.md) 里，而不是悄悄换掉实现。

**2. 确定性是被强制出来的，不是指望出来的。** 每一处并列都由分块 id 打
破，稠密投影带固定种子，分词器用的是固定的 FNV-1a 哈希，而不是 Python 那
个带盐的 `hash()`，JSON 输出也保持插入顺序。在任何一份输出里，唯一不确定
的数字就是延迟那一列，而它已经明确标注了这一点。也正因为如此，同一份语料
上的两次运行可以直接拿来对比。

**3. 在评测契约里，召回率优先于优雅。** 参数扫描报告的是文档级召回率，尽
管检索本身是分块级的；它还在多个检索器之间复用同一份索引。这两个选择都是
为了回答这个工具存在的那个问题（“我到底该上线哪个配方？”），而不是为了追
求分块层面的纯粹。代价是——分块级的冗余没有被直接惩罚——这一点连同能够修好
它的指标，一起写在 [docs/ROADMAP.md](docs/ROADMAP.md) 里。

**4. 报告首先是静态 HTML，其次才是可交互的。** 指标卡片、排行榜、热力矩
阵和条形图都由 Python 根据实测的行渲染出来，所以即便关掉 JavaScript、或
者直接进打印对话框，这个文件也是完整且正确的。那段内联脚本只是把同一批数
字（以 JSON 内嵌在页面里）重新渲染成同样的视图：切换指标或截断值、给某一
列排序、输入筛选词。没有 CDN、没有字体下载、没有任何网络请求，它照样能从
U 盘在气隙机器上打开；脚本缺失时退化成一张静态页面，而不是一张白屏。

## 性能

用 `python benchmarks/run.py` 在
[docs/benchmarks.md](docs/benchmarks.md) 记录的机器上测得（16 个 CPU，
Python 3.12.10，Windows 11）。完整表格和原始 JSON 见
[docs/benchmarks.md](docs/benchmarks.md) 与
[benchmarks/results.json](benchmarks/results.json)。

合成语料为 **10,539 篇文档 / 5.00 MB**，按 512/64 切分成
**11,355 个分块**，词表规模 **4,357 个词项**：

| 指标 | 数值 |
| --- | ---: |
| 索引构建 | 1.84 s |
| 索引在磁盘上的大小 | 10.08 MB |
| 索引重新加载 | 3.11 s |
| BM25 检索 | 3.18 ms/query |
| TF-IDF 检索 | 3.00 ms/query |
| BM25，121 个分块的示例语料 | 0.07 ms/query |
| 质量扫描，60 种配置 | 6.2 s |

检索的复杂度是 O(查询词项数 x 倒排记录数)，所以延迟跟语料规模走，而不是
跟扫描过的文档数量走。在 5 MB 文本上，BM25 单线程每秒能跑 315 次查询，而
且完全不依赖任何第三方库。

## 对比

| | rag-lite | [rank-bm25](https://github.com/dorianbrown/rank_bm25) | [BEIR](https://github.com/beir-cellar/beir) | [LlamaIndex](https://github.com/run-llama/llama_index) 检索评测 |
| --- | --- | --- | --- | --- |
| 运行时依赖 | 无 | numpy | torch、sentence-transformers、datasets | 很多 |
| 开箱即可离线使用 | 是 | 是 | 需要下载模型 | 需要模型 + API key |
| 检索器 | 5 个，从零实现 | 仅 BM25 变体 | 很多，基于模型 | 很多，基于模型 |
| 内置分块器 | 4 个，可切换 | 不适用 | 不适用 | 若干 |
| 不需要模型的重排序器 | 3 个 | 无 | 交叉编码器 | 交叉编码器 |
| 逐词项分数解释 | 有 | 无 | 无 | 无 |
| 一条命令跨分块器出排行榜 | 有 | 无 | 无 | 部分支持 |
| 对照已保存基线的回归门禁 | 有 | 无 | 无 | 无 |
| 训练型稠密检索质量 | 诚实地说：弱 | 不适用 | 最先进水平 | 最先进水平 |

BEIR 和 LlamaIndex 的稠密检索做得远比 `dense-lite` 将能做到的好，因为它
们用的是训练过的编码器。rag-lite 的赌注不一样：它是你*第一个*跑的离线工
具，用来判断那个昂贵的检索器到底值不值得接进来——而在那之后，它仍然可以当
作回归门禁继续用。

## 路线图

- 在当前的文档级召回率之外，再加一套分块级的相关性分级（graded nDCG），
  让分块冗余被惩罚，而不是被藏起来。
- 增加一个 `--holdout` 划分：在 dev 那一半数据上调整 `k1`/`b` 和融合权
  重，在另一半上报告结果，免得排行榜只是一个调参玩具。
- 把可选的 numpy 加速放进一个额外的安装项里，并附一份基准测试，说明它究
  竟买到了多少收益。
- 一个学习型稀疏检索器（用伪相关反馈近似 SPLADE 式的查询扩展），用现有的
  扫描流程来评测。
- 流式索引构建，让 500 MB 的语料也能建好索引，而不必把所有分块都留在内存
  里。

## 参与贡献

欢迎提 issue 和 pull request。请先读 [CONTRIBUTING.md](CONTRIBUTING.md)：
简短版本是只用标准库、输出保持确定、测试里不联网，并且文档里的每一个数
字都必须能由仓库里的某条命令复现。

```bash
python -m pytest -q                                    # 194 tests
python -m coverage run --source=src/rag_lite -m pytest # 95% line coverage
ruff check .                                           # line length 100
python benchmarks/run.py
```

覆盖率这个数字是测出来的，不是许愿：跑上面的命令，`coverage report` 会在
1,963 条语句上打印出 95%。

安全问题：见 [SECURITY.md](SECURITY.md)。

## 许可证

MIT —— 见 [LICENSE](LICENSE)。版权所有 (c) 2026 kele。

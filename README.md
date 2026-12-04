# 本地电影搜索与个性化推荐系统

这个项目用 MovieLens 实现中英文片名搜索、中文剧情检索、评分记录和个性化推荐。网页提供热门榜、ItemCF、LightGCN 和融合推荐。搜索实验记录命中率、目标名次和重排耗时，推荐实验按时间切分比较 Recall@10 和 NDCG@10。

## 从零运行

以下命令用于 Windows x64 的 PowerShell。准备 Python 3.11，然后在希望存放项目的目录执行。

~~~powershell
git clone https://github.com/lsy42706-dotcom/movie_recommender.git
cd movie_recommender
~~~

之后的命令都在仓库根目录运行。

### 安装项目依赖

~~~powershell
python --version
python -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -X utf8 -m pip --isolated install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.0'
& $python -X utf8 -m pip --isolated install --index-url https://pypi.org/simple -r requirements-movie.txt
& $python -X utf8 -m pip check
~~~

每条安装命令成功后再运行下一条。[依赖清单](requirements-movie.txt) 固定了项目依赖及其传递依赖。这里使用独立的 CPU 环境，其他实验小节也沿用变量 `$python`。打开新终端时，重新执行赋值行即可。

### 核验数据并重建产物

将 GroupLens 压缩包解压到 `datasets/ml-latest-small/`。目录内应直接包含 `movies.csv`、`ratings.csv` 和 `tags.csv`。数据校验会核对文件的 SHA-256。电影别名、剧情摘要、片段和评估查询表均随项目提供。 [MovieLens 下载](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) · [数据说明与使用条款](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

~~~powershell
& $python -X utf8 verify_reproduction.py --data-only
& $python -X utf8 semantic_search.py --download --device cpu `
  --extra-plots movie_plot_summaries_zh.csv --plot-fragments movie_plot_fragments_zh.csv `
  --index-dir outputs/semantic_search
& $python -X utf8 train_lightgcn.py --device cpu --epochs 1 --seed 42
~~~

首次建索引需要联网下载固定版本的 E5 模型。模型下载后，重建索引时可省略 `--download`。LightGCN 的 1 轮配置用于快速验收，正式实验使用 12 轮。训练和索引均由脚本写入 `outputs/`。

### 运行评估和功能验收

~~~powershell
& $python -X utf8 evaluate_movie_search.py --method semantic --cases search_eval_cases.csv
$index = (Get-ChildItem -LiteralPath 'outputs/semantic_search' -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
& $python -X utf8 evaluate_movie_search.py --method semantic --index-run $index `
  --cases search_plot_rerank_check_cases.csv --rerank-weight 0.05 --output-dir outputs/plot_rerank_eval
& $python -X utf8 verify_reproduction.py
& $python -X utf8 start_server.py
~~~

[验收脚本](verify_reproduction.py) 使用临时评分库，检查首页及静态文件、中文片名、剧情重排、评分读写、冷启动和三种个性化推荐。启动后可用浏览器实际搜索和评分，在运行服务的终端按 `Ctrl+C` 退出。 [本机首页](http://127.0.0.1:8000/)

如果已有同项目服务占用 `8000`，可在这个副本里执行 `& $python -X utf8 -m uvicorn server:app --host 127.0.0.1 --port 8001`，再访问 `8001`。发布源码时，模型缓存、生成产物和本地评分库由 `.gitignore` 排除。下方的报告链接指向随仓库提供的 CSV 结果样例，新副本可按命令重新生成报告。

### 干净环境复现记录

在单独的项目副本中使用 Windows x64、Python 3.11.16 和 PyTorch 2.14.0 CPU 版，从通过 SHA-256 校验的 MovieLens 快照开始。新环境通过 `pip check`，下载了固定版本的 E5 模型，重建了 9,742 条电影向量和 12 条片段向量。

固定的 12 条搜索查询全部命中前 10。重排验收的首位命中维持在 11/12，逐条名次变化与原记录一致。CPU 上以种子 42 训练 12 轮后，选中的 LightGCN 为 2 层，验证集 Recall@10 为 9.93%、NDCG@10 为 0.1890，测试集分别为 2.10% 和 0.0837。临时 HTTP 服务及功能验收均通过。

~~~powershell
& $python -X utf8 train_lightgcn.py --device cpu --epochs 12 --seed 42 --output-dir outputs/lightgcn_formal
~~~

## 第 45 周 · 读取电影和评分表

使用 GroupLens 的 MovieLens Small。数据放在仓库根目录下的 `datasets/ml-latest-small/`，这个目录直接包含 `movies.csv` 和 `ratings.csv`。 [官方数据下载](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) · [字段说明](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

按上面的步骤解压数据。首次核对时，预计有 **9,742 部电影**与 **100,836 条评分**。 [官方数据规模说明](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

在 VS Code 的 PowerShell 终端运行。

~~~powershell
& $python -X utf8 inspect_data.py
~~~

[检查脚本](inspect_data.py) 显示两张表的行数和评分表的前五行。先看 `ratings.csv` 的 `userId`、`movieId`、`rating`、`timestamp`。一行对应某个用户在某个时间对某部电影给出的一次评分。`movies.csv` 用 `movieId` 对应片名和类型。

## 进阶实验 · LightGCN 图推荐

[训练脚本](train_lightgcn.py) 将训练期 4 星及以上的评分转换为用户与电影之间的边。每层传播按节点度归一化地汇总邻居向量，最后平均第 0 层到第 K 层的向量，再用用户与电影向量的点积排序。0 层直接使用向量做点积，相当于用 BPR 训练的矩阵分解。 [LightGCN 原论文](https://arxiv.org/abs/2002.02126)

在电影项目目录的 PowerShell 终端运行。

~~~powershell
& $python -X utf8 train_lightgcn.py
~~~

默认用固定种子给每个层数训练 12 轮，自动选择 CUDA 或 CPU。添加 `--device cpu` 可以指定 CPU，添加 `--epochs 1` 可以快速试跑。

- **数据切分**沿用全局时间的 70% 和 85% 分界点。训练图只取训练期的高分关系。训练时从该用户训练期未评分的电影中采样负例。
- **排名评估**使用相同的候选片库、用户和高分目标，对照热门榜、两种 ItemCF 和 0 至 3 层模型。各用户的 Recall@10 和 NDCG@10 等权平均。候选范围为训练期收到过高分、且该用户尚未在训练期评分的电影。
- **模型选择**先按验证 NDCG@10 选轮次和图模型层数，并用 Recall@10 打破同分。随后评估测试期的结果。报告只纳入具有训练高分历史且有可推荐目标的用户。

每次运行在 `outputs/lightgcn/` 下生成一个独立目录。`training_history.csv` 记录逐轮结果，`validation_summary.csv` 和 `test_summary.csv` 汇总各方法，`recommendation_samples.csv` 保存已选图模型对验证用户的 Top 10 样例。目录内还有 `lightgcn.pt` 和记录参数及数据分界点的 `experiment.json`。

启动网站后，点击首页导航中的「算法对比」。页面读取最新实验的 `recommendation_comparison.json`，按验证用户并排显示 ItemCF 与 LightGCN 的榜单。命中表示该用户在验证期给这部候选电影打了 4 星及以上。名次变化以 ItemCF 为参照。

启动服务后，可访问 [本机图推荐接口](http://127.0.0.1:8000/recommendations/graph) 体验新用户推荐。接口读取「我的评分」，将模型里可找到的 4 星及以上电影向量取平均，再按点积推荐至多 10 部未评分电影。`seed_count` 表示参与计算的电影数。暂无可用高分电影或图模型时，接口返回热门榜。

首页推荐区可切换「ItemCF」和「图向量推荐」。保存评分后，网站使用当前选中的算法重新生成榜单。

首次 CUDA 实验使用种子 42。2 层模型在验证集 15 位用户上取得 9.93% 的 Recall@10 和 0.1890 的 NDCG@10，在测试集 9 位用户上分别为 2.10% 和 0.0837。同一批测试用户上，热门榜的结果为 3.69% 和 0.0950。该对照适合观察层数的影响，样本规模也值得在解读时一并记录。 [验证结果](reports/lightgcn-validation.csv) · [测试结果](reports/lightgcn-test.csv)

## 搜索评估 · TF-IDF 基线

[固定查询表](search_eval_cases.csv) 覆盖 4 部电影，每部电影各有英文片名、中文片名和剧情描述查询。相关电影使用 MovieLens 的 `movieId` 标注，多个编号可用 `|` 分隔。剧情查询为人工改写。 [玩具总动员](https://www.pixar.com/toy-story) · [侏罗纪公园](https://www.universalpicturesathome.com/movies/jurassic-park) · [黑客帝国](https://catalog.afi.com/Catalog/moviedetails/61230) · [阿波罗 13 号](https://www.universalpicturesathome.com/movies/apollo-13)

在电影项目目录运行。

~~~powershell
& $python -X utf8 evaluate_movie_search.py
~~~

[评估脚本](evaluate_movie_search.py) 默认运行 TF-IDF 基线，输出到 `outputs/search_eval/` 的独立运行目录。`tfidf_details.csv` 保存每条查询的返回数量、第一条结果和目标名次，目标未进入前 10 时名次留空。`tfidf_summary.csv` 分类型统计 Hit@10，即前 10 条出现至少一部指定电影的查询比例。这组小样本适合做功能对照。

[手工别名表](movie_aliases.csv) 和 [Wikidata 中文片名表](movie_aliases_wikidata.csv) 将中文片名关联到 MovieLens 编号。导入时用 `links.csv` 的 IMDb 编号匹配 Wikidata 条目，保留其中的中文名称和别名。导入表包含 25,855 条名称，覆盖电影目录中 9,742 部影片的 8,930 部。每行保留 `wikidata_id` 和语言代码，可追溯原条目。 [Wikidata 数据许可](https://www.wikidata.org/wiki/Wikidata:Licensing)

首页的「片名搜索」按完整片名、开头匹配、片中匹配和错字容错的顺序排列。同一部电影只显示一次。三个及以上字符的查询允许一处替换、增删或相邻顺序颠倒。结果显示命中的中文译名和原片名。括号里的年份用于选择版本，支持全角、半角及「年」字。英文片名仍使用 TF-IDF。

可在网页输入「玩具总动员」「玩具总」和「玩具总栋员」，依次查看完整、部分和相似片名匹配。若某部电影缺少想搜的中文译名，可在手工别名表按 `movieId` 添加译名，重启服务后生效。给评估命令加上 `--method alias`，可用固定查询表复跑片名搜索，结果写入 `alias_details.csv` 和 `alias_summary.csv`。

## 进阶实验 · 本机中文剧情搜索

1. 打开首页，选择「剧情搜索」，输入「三名航天员放弃登月，借备用舱返航」，点击「搜索电影」。使用中英双语索引时，《阿波罗 13 号》排在第 1 位。首次查询会加载本机模型。结果卡片显示用于排序的语义相似度。
2. 查询已知片名时切回「片名搜索」。可输入「阿波罗13号（1995）」验证中文别名匹配。 [本机首页](http://127.0.0.1:8000/#search)

[建索引脚本](semantic_search.py) 把片名、类型、用户标签、手工别名和可用剧情组成检索文档。[剧情补充表](movie_plot_summaries.csv) 收录 8 部电影的英文剧情摘要，每条附有出处。模型为文档加上 `passage:` 前缀，为查询加上 `query:` 前缀，再按注意力掩码做平均池化和向量归一化。网页在 CPU 上编码每条查询，用点积给 9,742 部电影排序。脚本默认检测 CUDA 来批量建索引。 [多语言 E5 模型说明](https://huggingface.co/intfloat/multilingual-e5-small)

在电影项目目录的 PowerShell 终端重跑。第一次建索引时，在第一条命令末尾加 `--download`。

~~~powershell
& $python -X utf8 semantic_search.py --extra-plots movie_plot_summaries_zh.csv --plot-fragments movie_plot_fragments_zh.csv --index-dir outputs/semantic_search
& $python -X utf8 evaluate_movie_search.py --method semantic
& $python -X utf8 start_server.py
~~~

建索引会生成 `documents.csv` 和 `index.pt`。带 `--plot-fragments` 时，还会生成 `plot_fragments.csv` 和 `fragment_index.pt`。服务每次查询选择 `outputs/semantic_search` 下最新的完整索引。补充剧情时按 `movieId` 在对应表中添加文本和来源，再运行上面的建索引命令。

### 初版固定 12 条查询的 Hit@10

| 方法 | 英文片名 | 中文片名 | 剧情描述 | 全部 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 4/4 | 0/4 | 0/4 | 4/12 |
| 别名 + TF-IDF | 4/4 | 4/4 | 0/4 | 8/12 |
| 多语言 E5（英文摘要） | 4/4 | 3/4 | 2/4 | 9/12 |

E5 在剧情模式下把《侏罗纪公园》和《阿波罗 13 号》都排到了第 1 位。《玩具总动员》和《黑客帝国》的描述仍未命中前 10。4 部目标电影都已有人工整理的英文摘要，因此结果只反映这组查询和当前剧情覆盖。每条查询的目标名次和返回编号见评估明细。 [评估明细](reports/search-first-baseline.csv)

网页另试了同一电影的不同写法。「科学家参观一座有恐龙的海岛，围栏断电以后出事了」未把《侏罗纪公园》召回前 10。评估时可以给同一部电影准备多种独立写法，再观察命中是否稳定。

## 对照实验 · 中文短剧情片段

[固定测试表](search_plot_fragment_cases.csv) 为 8 部电影各准备了 2 条中文片段，以 `movieId` 标注目标。基线沿用英文剧情摘要，双语版在同一部电影的英文摘要后追加[中文摘要](movie_plot_summaries_zh.csv)，来源与英文摘要一致。两轮都用同一版本的 E5 编码器和同一份 9,742 部影片目录。索引核查显示，8 条电影文档发生变化，变化后最长为 150 个 token，低于 192 个 token 的上限。

| 摘要版本 | Hit@1 | Hit@10 |
| --- | ---: | ---: |
| 英文 | 1/16（6.25%） | 1/16（6.25%） |
| 英文加中文 | 10/16（62.5%） | 16/16（100%） |

「登月计划取消后三个人用小舱保命」在双语版中将《阿波罗 13 号》排到第 1。「玩具收藏家把牛仔玩偶带走了」将《玩具总动员 2》排到第 2。逐条对照表中的空白名次表示目标未进入前 10。16 条查询全部指向有摘要的电影，并且查询和摘要取材于相同的故事线。这组数字描述的是当前小样本的效果。 [逐条对照](reports/plot-fragment-comparison.csv)

### 在 PowerShell 中复跑

在仓库根目录。下面在实验目录构建英文索引和双语索引，供同一批查询对照。

~~~powershell
& $python -X utf8 semantic_search.py --index-dir outputs/semantic_search_experiments/english
$english = (Get-ChildItem -LiteralPath 'outputs/semantic_search_experiments/english' -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
& $python -X utf8 evaluate_movie_search.py --method semantic --cases search_plot_fragment_cases.csv --index-run $english --output-dir outputs/plot_fragment_eval/english

& $python -X utf8 semantic_search.py --extra-plots movie_plot_summaries_zh.csv
$bilingual = (Get-ChildItem -LiteralPath 'outputs/semantic_search_experiments' -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
& $python -X utf8 evaluate_movie_search.py --method semantic --cases search_plot_fragment_cases.csv --index-run $bilingual --output-dir outputs/plot_fragment_eval/bilingual
~~~

双语索引保存在 `outputs/semantic_search_experiments/`。两个评估目录中的 `semantic_summary.csv` 汇总 Hit@10，`semantic_details.csv` 保存目标名次和返回的电影编号。

## 双语索引 · 新查询复测

[新增查询表](search_plot_holdout_cases.csv) 有 16 条中文剧情描述，每条指向一部电影。其中 8 部有剧情摘要，另 8 部只有目录资料。使用相同的候选目录和 E5 模型复测，结果如下。

| 目标电影的资料 | 英文摘要索引 Hit@10 | 双语摘要索引 Hit@10 |
| --- | ---: | ---: |
| 有剧情摘要 | 0/8 | 8/8 |
| 缺少剧情摘要 | 0/8 | 0/8 |
| 合计 | 0/16 | 8/16 |

双语版对已有摘要的电影取得 5/8 的首位命中。「两件活玩具追赶搬家车找回小主人」把《玩具总动员》排到第 2，首位是续集。另外，双语版在最初的 12 条查询里全部命中前 10。两批查询都是人工小样本，未覆盖的影片依赖片名、类型和已有标签。 [英文结果](reports/plot-holdout-english.csv) · [双语结果](reports/plot-holdout-bilingual.csv) · [12 条回归结果](reports/plot-holdout-regression.csv)

构建好网页双语索引后，在项目目录运行下面这条命令可复测新增查询。评估脚本会和网页一样读取最新完整索引。

~~~powershell
& $python -X utf8 evaluate_movie_search.py --method semantic --cases search_plot_holdout_cases.csv --output-dir outputs/plot_holdout_eval/live
~~~

## 剧情片段检索与排名复测

[剧情片段表](movie_plot_fragments_zh.csv) 给 6 部容易混淆的电影各写了 2 条有辨识度的情节，比如玩具被收藏家带走与安迪一家搬家。检索时，E5 分别计算查询与整部电影文档、各个片段的相似度。每部电影用最高分参与排序，同一部电影在榜单里只出现一次。对照实验复用了相同的 E5 配置，核验了 9,742 条电影文档及其向量完全一致。

| 查询组 | 数量 | 基线首位命中 | 片段版首位命中 | 目标排名下滑 |
| --- | ---: | ---: | ---: | ---: |
| 排名难例 | 7 | 0 | 4 | 0 |
| 原首位对照 | 17 | 17 | 17 | 0 |
| 新增写法 | 6 | 4 | 6 | 0 |
| 初版查询 | 12 | 12 | 12 | 0 |
| 双语索引留出查询 | 16 | 11 | 12 | 0 |

两版均在这 58 条查询上命中前 10。结果覆盖手工标注的这批查询，片段增强覆盖 6 部电影。[查询表](search_plot_fragment_regression_cases.csv) · [排名对照明细](reports/plot-fragment-regression.csv)

在仓库根目录下重建双语摘要基线，再和「从零运行」生成的片段索引比较。也可把 `$candidate` 指向另一次已完成的候选索引。

~~~powershell
$baselineDir = 'outputs/semantic_search_experiments/repro_bilingual'
& $python -X utf8 semantic_search.py --device cpu --extra-plots movie_plot_summaries_zh.csv --index-dir $baselineDir
$baseline = (Get-ChildItem -LiteralPath $baselineDir -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
$candidate = (Get-ChildItem -LiteralPath 'outputs/semantic_search' -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
$suites = @('search_plot_fragment_regression_cases', 'search_eval_cases', 'search_plot_holdout_cases')
foreach ($suite in $suites) {
    & $python -X utf8 evaluate_movie_search.py --method semantic --cases "$suite.csv" `
      --index-run $baseline --compare-index-run $candidate --output-dir "outputs/plot_fragment_monitor/$suite" `
      --fail-on-regression
    if ($LASTEXITCODE -ne 0) { break }
}
~~~

报告汇总首位命中、前 10 命中及目标排名升降，明细保留两版名次与首位片名。检测到目标排名下滑时，`--fail-on-regression` 会先保存报告，再返回非零退出码。未进前 10 的查询在比较时按第 11 位处理。

## 剧情搜索 · 关键词重排实验

打开「剧情搜索」，勾选「关键词重排（实验）」后提交。可以用「出舱作业的人被轨道碎片冲散，得借别的飞行器返回地面」分别搜索两次。E5 原榜首位是《阿波罗 13 号》，关键词重排后首位是《地心引力》。

[重排模块](plot_rerank.py) 从当前索引读取剧情摘要和片段，以连续的 2 个或 3 个汉字为特征拟合 TF-IDF，再对 E5 召回的前 10 部电影打分。每部电影取自身剧情文本的最高 TF-IDF 余弦相似度。最终排序分为 `E5 相似度 + 0.05 × TF-IDF 相似度`，页面继续显示 E5 相似度供参考。

| 用例 | 首位命中 E5 → 重排 | MRR@10 E5 → 重排 | 排名上升 | 排名下滑 |
| --- | ---: | ---: | ---: | ---: |
| 原有 58 条回归查询 | 51 → 55 | 0.9325 → 0.9684 | 5 | 0 |
| 用于校准权重的 20 条新查询 | 20 → 20 | 1.0000 → 1.0000 | 0 | 0 |
| 校准后单独验收的 12 条查询 | 11 → 11 | 0.9583 → 0.9583 | 1 | 1 |

90 条查询都保留了相同的前 10 候选。验收中，《黑客帝国》从第 2 升到第 1，《侏罗纪公园 2》从第 1 降到第 2，因此重排保留为手动勾选的实验选项。首批 30 条查询中，预热后的重排阶段 P95 约为 1.5 毫秒。 [验收明细](reports/plot-rerank-check.csv) · [计时报告](reports/plot-rerank-latency.csv)

在仓库根目录下复测。`--rerank-weight` 会用同一份索引比较原榜和重排榜。`semantic_latency.csv` 记录预热后的 P50、P95，每条查询只运行一次 E5 召回，再记录增加的重排用时。

~~~powershell
$index = (Get-ChildItem -LiteralPath 'outputs/semantic_search' -Directory -Filter 'index-*' |
  Sort-Object Name | Select-Object -Last 1).FullName
& $python -X utf8 evaluate_movie_search.py --method semantic --index-run $index `
  --cases search_plot_rerank_check_cases.csv --rerank-weight 0.05 --output-dir outputs/plot_rerank_eval
~~~

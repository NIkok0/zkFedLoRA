# zkFedLoRA 论文

[阅读 PDF](zkFedLoRA.pdf) · [LaTeX 主稿](main.tex) · [参考文献](references.bib) · [中文大纲](writing/outline.md) · [实验依据](writing/evidence.md)

英文正文、公式、算法和表格统一在 [main.tex](main.tex) 修改。[旧版 Markdown](zkFedLoRA.md) 保留原章节链接，供对照。作者和投稿期刊确定后，更新 `\author`、`\markboth` 和 `\hypersetup` 中的署名信息。

## 编译

使用含 IEEEtran、algorithm2e 和常用数学、制表宏包的 TeX Live。在线编辑时，把 `main.tex`、`references.bib` 和 [figures](figures/) 中的两份 PDF 放在同一项目，保留 `figures/` 目录，选择 pdfLaTeX 和 BibTeX。

从仓库根目录执行以下命令即可更新预览。

```bash
cd paper
set -e
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
cp main.pdf zkFedLoRA.pdf
```

## 更新图表

普通编译直接使用两张矢量 PDF。实验归档更新后，在 `paper/` 目录运行下列脚本，同时生成 LaTeX 使用的 PDF 和写作笔记使用的可编辑 SVG。脚本只读取归档，无需启动训练或证明任务。

| 图 | 数据与口径 | 输出 |
|---|---|---|
| 图 1 · 候选选择 | [48 轮配对](writing/evidence.md#同轮交叉核对)，双误差分别除以 1/500 | [PDF](figures/motivation.pdf) · [SVG](writing/figures/motivation.svg) |
| 图 2 · 证明成本 | [36 组配置及 20 对计时](writing/evidence.md#图-2b-取数与解读)，区分逐对比值与中位数之比 | [PDF](figures/boundary.pdf) · [SVG](writing/figures/boundary.svg) |

本版使用 Matplotlib 3.10.8 和 Liberation Sans。按双栏宽度 181.5 mm 排版，图 1 高 62 mm，图 2 高 71 mm。

```bash
set -e
python writing/figures/motivation.py
python writing/figures/boundary.py
```

[印刷检查记录](writing/figures/print-checks.json)以每张 PDF 的 SHA-256 标识版本，保存字号、面板对齐和文字碰撞检查结果。重绘后需重新检查，旧报告仅对应原文件。

表格数值和文中的统计量需按[证据表](writing/evidence.md)核对后手动更新，再重新编译。当前快照中 P3.3.5 的 36 组配置有 35 组可同机比较，剩余 256 × 8 × 16 缺 Dense 计时。另见[补实验索引](../experiments/results/utility/release_audit/README.md)。

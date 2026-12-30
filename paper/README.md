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

普通编译直接使用矢量 PDF。实验归档更新后，在 `paper/` 目录使用 Matplotlib 和 Inkscape 重建图 1、图 2。脚本只读取归档，编译和制图均无需启动训练或证明任务。

```bash
set -e
for name in motivation boundary; do
  python "writing/figures/$name.py"
  inkscape "writing/figures/$name.svg" --export-filename="figures/$name.pdf"
done
```

表格数值和文中的统计量需按[证据表](writing/evidence.md)核对后手动更新，再重新编译。当前快照中 P3.3.5 的 36 组配置有 34 组可同机比较，跨机和缺测各 1 组。

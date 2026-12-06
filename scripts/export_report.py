"""Выполнить ноутбук и создать автономный отчёт с формулами MathML."""

import argparse
from pathlib import Path

import nbformat
from bs4 import BeautifulSoup
from jinja2 import pass_context
from latex2mathml.converter import convert
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from nbconvert.filters.markdown_mistune import IPythonRenderer, MarkdownWithMath

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "project.ipynb"


class MathRenderer(IPythonRenderer):
    def block_math(self, body):
        return convert(body.strip(), display="block")

    def multiline_math(self, text):
        return self.block_math(text.strip().removeprefix("$$").removesuffix("$$"))

    def latex_environment(self, name, body):
        return self.block_math(r"\begin{" + name + "}" + body + r"\end{" + name + "}")

    def inline_math(self, body):
        return convert(body)


class Report(HTMLExporter):
    @pass_context
    def markdown2html(self, context, source):
        renderer = MathRenderer(escape=False, attachments=context.get("cell", {}).get("attachments", {}))
        return MarkdownWithMath(renderer=renderer).render(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "report")
    parser.add_argument("--executed", type=Path, help="Экспортировать уже выполненную копию ноутбука.")
    args = parser.parse_args()
    notebook = nbformat.read(args.executed or SOURCE, as_version=4)
    if not args.executed:
        NotebookClient(notebook, timeout=600, resources={"metadata": {"path": str(SOURCE.parent)}}).execute()
    if any(not cell.execution_count or any(out.output_type == "error" for out in cell.outputs)
           for cell in notebook.cells if cell.cell_type == "code"):
        raise RuntimeError("В ноутбуке есть невыполненные ячейки или ошибки.")
    notebook.metadata["title"] = "SLUPIS · Оценка Range Accrual на USD/RUB"
    exporter = Report(
        extra_template_paths=[str(Path(__file__).resolve().parent)],
        template_file="offline.html.j2", language_code="ru",
    )
    html, _ = exporter.from_notebook_node(notebook)
    report = BeautifulSoup(html, "html.parser")
    if not report.find("math") or not report.find("img"):
        raise RuntimeError("В HTML не попали формулы или графики.")
    if any(not item.get("src", "").startswith("data:") for item in report.find_all("img")):
        raise RuntimeError("В отчёте остались внешние изображения.")
    if report.find("script", src=True) or report.find("link", rel="stylesheet"):
        raise RuntimeError("В отчёте остались внешние ресурсы.")
    args.output.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.output / "project.ipynb")
    (args.output / "project.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()

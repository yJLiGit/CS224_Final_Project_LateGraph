"""Execute the code cells of a notebook in a single Python namespace and save their actual outputs into the .ipynb file.

What gets saved is what Jupyter would display: printed text, the value of each cell's final expression (as text, plus
HTML when the object offers it), and matplotlib figures shown at plt.show() or left open at the end of a cell. No
Jupyter kernel is needed, so it works where none can be started.

  python bake_outputs.py in.ipynb out.ipynb CODE_DIR

After each code cell it prints "cell <n>: <k> outputs, <s>s", and when done "all <n> code cells ran in <s>s -> <out>"
(make_notebook_final.py parses these lines to time each section).
"""
import ast
import base64
import contextlib
import io
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402 (imported after the path setup)
import nbformat                      # noqa: E402 (imported after the path setup)

src_path, out_path, code_dir = sys.argv[1:4]
os.environ["LATEGRAPH_CODE"] = code_dir
warnings.filterwarnings("ignore")
notebook = nbformat.read(src_path, as_version=4)
namespace = {"__name__": "__main__"}
captured = dict(outputs=[], out=io.StringIO(), err=io.StringIO())


def flush_streams():
    """Move the text printed since the last flush into stream outputs (stdout first, then stderr)."""
    for stream, name in (("out", "stdout"), ("err", "stderr")):
        buffer = captured[stream]
        if buffer.getvalue():
            captured["outputs"].append(nbformat.v4.new_output("stream", name=name, text=buffer.getvalue()))
            buffer.seek(0)
            buffer.truncate(0)


def grab_figures():
    """Save each open matplotlib figure as a PNG output, in creation order, and then close it."""
    for number in plt.get_fignums():
        figure = plt.figure(number)
        png = io.BytesIO()
        figure.savefig(png, format="png", bbox_inches="tight", dpi=100)
        width, height = figure.get_size_inches() * figure.dpi
        captured["outputs"].append(nbformat.v4.new_output(
            "display_data", data={"image/png": base64.b64encode(png.getvalue()).decode(),
                                  "text/plain": f"<Figure size {width:.0f}x{height:.0f} with {len(figure.axes)} Axes>"}))
        plt.close(figure)


def show(*args, **kwargs):
    """What plt.show() does inside a cell: emit the text printed so far, then the figures, in the order a notebook
    shows them."""
    flush_streams()
    grab_figures()


def run_cell(source: str, number: int):
    """Run one cell and return the value of its last line when that line is an expression (otherwise None)."""
    tree = ast.parse(source)
    last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    with contextlib.redirect_stdout(captured["out"]), contextlib.redirect_stderr(captured["err"]):
        exec(compile(tree, f"<cell {number}>", "exec"), namespace)
        return eval(compile(last, f"<cell {number}>", "eval"), namespace) if last is not None else None


plt.show = show
started, n_code = time.time(), 0
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    n_code += 1
    cell_started = time.time()
    captured["outputs"] = []
    value = run_cell(cell.source, n_code)
    flush_streams()
    grab_figures()
    if value is not None:
        data = {"text/plain": repr(value)}
        html = getattr(value, "_repr_html_", lambda: None)()
        if html:
            data["text/html"] = html
        captured["outputs"].append(nbformat.v4.new_output("execute_result", data=data, execution_count=n_code))
    cell.outputs, cell.execution_count = captured["outputs"], n_code
    print(f"cell {n_code}: {len(cell.outputs)} outputs, {time.time() - cell_started:.0f}s", flush=True)
nbformat.write(notebook, out_path)
print(f"all {n_code} code cells ran in {time.time() - started:.0f}s -> {out_path}")

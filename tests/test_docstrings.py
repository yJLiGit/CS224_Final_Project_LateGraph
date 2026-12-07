"""Each class and function in the lategraph package, nested ones included, has a docstring (the notebook promises
this for the helpers its sections use)."""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "lategraph"
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def test_every_definition_has_a_docstring():
    """Go through the syntax tree of each module and collect the definitions that lack a docstring; the list must be
    empty."""
    missing = []
    for module in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, DEFINITIONS) and ast.get_docstring(node) is None:
                missing.append(f"{module.name}:{node.lineno} {node.name}")
    assert not missing, missing

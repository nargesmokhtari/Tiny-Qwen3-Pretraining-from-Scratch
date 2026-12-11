import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paths = sorted((root / "notebooks").glob("*.ipynb"))
assert len(paths) == 2, "Expected two notebooks"
for path in paths:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4 and data["cells"]
    for i, cell in enumerate(data["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and not cell["outputs"]
        source = "".join(cell["source"])
        python = "\n".join(line for line in source.splitlines()
                           if not line.startswith(("%", "!")))
        ast.parse(python, filename=f"{path.name}:cell-{i}")
    print(f"PASS: {path.name}")

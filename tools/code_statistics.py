"""Count first-party source lines and enumerate binary model assets."""
import ast
from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
import tokenize

from study_paths import REPOSITORY

COMPONENTS = {
    "simulation_platform/electrical": "Multiport electrical dynamics",
    "simulation_platform/electrothermal": "Device loss, heat transport and fatigue",
    "simulation_platform/network_and_compute": "Feeder, compute fabric and checkpoints",
    "simulation_platform/replay": "Time-domain replay and identification",
    "simulation_platform/simscape": "MATLAB and Simscape plant models",
    "case_studies/workload_and_inputs": "Workload calibration and study inputs",
    "case_studies/dispatch_and_control": "Normal dispatch and coordinated control",
    "case_studies/fault_recovery": "Contingencies and service restoration",
    "case_studies/flexibility_domains": "Flexibility regions and certification",
    "case_studies/robustness": "Uncertainty and out-of-sample tests",
    "case_studies/validation": "Model validation and result tables",
    "tools": "Reproduction and repository utilities",
}
TOP_LEVEL = {
    "simulation_platform": "Simulation platform",
    "case_studies": "Case studies",
    "tools": "Reproduction and repository utilities",
}
FIELDS = ("files", "code_lines", "comment_or_doc_lines", "blank_lines", "physical_lines")
LANGUAGES = {".py": "Python", ".m": "MATLAB", ".ssc": "Simscape language"}
IGNORED = {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
           tokenize.INDENT, tokenize.DEDENT}

def python_lines(source):
    """Identify executable and declarative lines, including continued statements."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstrings.add((first.lineno, first.end_lineno))
    used = set()
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type in IGNORED or (token.type == tokenize.STRING and (token.start[0], token.end[0]) in docstrings):
            continue
        if token.string.strip():
            used.update(range(token.start[0], token.end[0] + 1))
    summary = (ast.get_docstring(tree) or "").splitlines()
    return used, summary[0] if summary else ""

def matlab_lines(lines):
    used, block = set(), False
    for n, line in enumerate(lines, 1):
        s = line.strip()
        if block:
            block = s != "%}"
        elif s == "%{":
            block = True
        elif s and not s.startswith("%"):
            used.add(n)
    summary = next((s.lstrip()[1:].strip() for s in lines[:14]
                    if s.lstrip().startswith("%") and len(s.strip()) > 2), "")
    return used, summary

def source_rows():
    for group in COMPONENTS:
        files = list((REPOSITORY / group).rglob("*"))
        if group == "tools":
            files.extend(REPOSITORY.glob("*.py"))
        for path in sorted(p for p in files if p.is_file() and p.suffix in LANGUAGES):
            source = path.read_text(encoding="utf-8-sig")
            lines = source.splitlines()
            code, summary = python_lines(source) if path.suffix == ".py" else matlab_lines(lines)
            blank = sum(not line.strip() for line in lines)
            count = sum(bool(line.strip()) and i in code for i, line in enumerate(lines, 1))
            yield {"path": path.relative_to(REPOSITORY).as_posix(), "section": TOP_LEVEL[group.split("/")[0]],
                   "component": COMPONENTS[group], "language": LANGUAGES[path.suffix], "files": 1,
                   "code_lines": count, "comment_or_doc_lines": len(lines) - blank - count,
                   "blank_lines": blank, "physical_lines": len(lines), "description": summary}

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def sum_rows(rows):
    counts = Counter()
    for row in rows:
        counts.update({key: row[key] for key in FIELDS})
    return counts

def report_table(rows, key):
    result = ["| " + key + " | Files | Source lines | Comment / doc lines | Blank lines | Physical lines |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, values in rows:
        result.append("| " + label + " | " + " | ".join(f"{values[k]:,}" for k in FIELDS) + " |")
    return "\n".join(result)

def generate():
    rows = list(source_rows())
    metadata, docs = REPOSITORY / "metadata", REPOSITORY / "docs"
    docs.mkdir(exist_ok=True)
    write_csv(metadata / "source_files.csv", rows, ["path", "section", "component", "language", *FIELDS[1:], "description"])
    components, sections, languages = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        components[row["section"], row["component"]].append(row)
        sections[row["section"]].append(row)
        languages[row["language"]].append(row)
    summaries = [{"section": s, "component": c, **sum_rows(items)} for (s, c), items in components.items()]
    write_csv(metadata / "code_statistics.csv", summaries, ["section", "component", *FIELDS])
    generated = sorted((REPOSITORY / "simulation_platform/generated").glob("port_physics.[ch]"))
    models = sorted((REPOSITORY / "simulation_platform/simscape").glob("*.slx"))
    title = ["# Source code inventory", "", "## By section", "",
             report_table([(s, sum_rows(v)) for s, v in sections.items()] + [("Total", sum_rows(rows))], "Section"),
             "", "## By scientific component", "",
             report_table([(r["component"], r) for r in summaries], "Component"), "", "## By language", "",
             report_table([(lang, sum_rows(v)) for lang, v in languages.items()], "Language"),
             "", "## Counting method", "",
             "The inventory covers the first-party Python, MATLAB and Simscape language files in this release. "
             "A source line is a physical line containing code or a declaration. A continued statement can span several lines. "
             "A line with code and an inline comment counts once as source. Python docstrings and comment-only lines "
             "appear in the comment / doc column. Whitespace-only lines count as blank, including inside docstrings. "
             "The three columns add to the physical line count.",
             "", f"The {len(models)} binary Simulink assets comprise two plants and one component library. "
             "Their block diagrams are counted as model files. MATLAB builders and Simscape component definitions "
             "appear in the source totals above.",
             "", "## Generated derivative kernel", "",
             "| File | Physical lines |", "|---|---:|"]
    for p in generated:
        title.append(f"| {p.name} | {len(p.read_bytes().splitlines()):,} |")
    title.extend(["", "CasADi generates the C implementation and header from the Python operating-point equations. "
                  "These files are reported separately. Source totals exclude raw data, numerical results, PDFs, "
                  "third-party software and unpacked MATLAB model XML.", "",
                  "Run `python reproduce.py stats` from the repository root to regenerate this page and both CSV inventories.",
                  "", "[Per-file inventory](../metadata/source_files.csv) · [Per-component totals](../metadata/code_statistics.csv)", ""])
    (docs / "code_statistics.md").write_bytes("\n".join(title).encode("utf-8"))
    print(report_table([(s, sum_rows(v)) for s, v in sections.items()] + [("Total", sum_rows(rows))], "Section"))


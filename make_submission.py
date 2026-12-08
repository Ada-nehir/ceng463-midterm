"""Build the submission archive  CENG463_Midterm_<StudentID>.zip

Usage (from the project root):   python make_submission.py 2021123456

Packs the LaTeX source and compiled PDF, the code, requirements.txt, README,
data, and all saved tables / figures / summaries. Skips caches and LaTeX
build files. Warns if placeholders are still in the report.
"""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if len(sys.argv) != 2 or not re.fullmatch(r"\w+", sys.argv[1]):
    sys.exit("usage: python make_submission.py <StudentID>")
sid = sys.argv[1]

tex = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "report").rglob("*.tex"))
left = sorted(set(re.findall(r"\\STUDENT\{[^}]{0,60}", tex)))
if left:
    print("WARNING: placeholders still in the report (replace them, recompile, then re-run):")
    for s in left:
        print("   ", s.replace("\n", " "))
if "USERNAME" in (ROOT / "README.md").read_text() or "<ADD YOUR GITHUB LINK>" in (ROOT / "README.md").read_text():
    print("WARNING: README.md still has the placeholder repository link.")
if not (ROOT / "report" / "main.pdf").exists():
    sys.exit("report/main.pdf not found: compile the report first.")

skip_dirs = {"__pycache__", ".venv", ".git", ".ipynb_checkpoints"}
skip_ext = {".aux", ".log", ".out", ".toc", ".pyc"}
out = ROOT / f"CENG463_Midterm_{sid}.zip"
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_dir() or skip_dirs & set(rel.parts) or p.suffix in skip_ext:
            continue
        if p.name.startswith("CENG463_Midterm_") and p.suffix == ".zip":
            continue
        z.write(p, Path(f"CENG463_Midterm_{sid}") / rel)
        n += 1
print(f"wrote {out.name}: {n} files, {out.stat().st_size / 1e6:.1f} MB")

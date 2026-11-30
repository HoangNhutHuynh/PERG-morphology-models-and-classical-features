import shutil, re, os, sys, py_compile
from pathlib import Path
ROOT = Path(sys.argv[1])            # .../perg-ioba
OUT = ROOT / "github" / "perg-ioba-morphology"
SRC_B, SRC_I = ROOT / "Đề xuất 1 — BEAM-PERG", ROOT / "Đề xuất 2 — IOTA"
HEADER = ("# Copyright (c) 2026 Hoang Nhut Huynh\n"
          "# Author: Hoang Nhut Huynh\n"
          "# PERG-IOBA morphology models (BEAM-PERG and IOTA). Released under the MIT License.\n")
REPL = [
    ('("BEAM-PERG — Kế hoạch thí nghiệm cố định trước (study plan).md", v1.0, 2026-11-23).', '(v1.0, 2026-11-23).'),
    ('"IOTA — Kế hoạch thí nghiệm cố định trước (study plan).md" (v1.0, 2026-11-23).', 'the pre-specified IOTA study plan (v1.0, 2026-11-23).'),
    ("is a protocol deviation -> log it in the plan's Deviation log.", "is a protocol deviation."),
    ('# "Đề xuất 1 — BEAM-PERG"', '# beam_perg/'),
    ('# "Đề xuất 2 — IOTA"', '# iota/'),
    ('"Đề xuất 1 — BEAM-PERG"', '"beam_perg"'),
    ("Chiến lược v2", "revised analysis plan v2"),
    ("'Phản biện Signed-WFR.md' §1", "an internal review note"),
    ("'Phản biện Signed-WFR.md'", "an internal review note"),
]
DATA_OLD = '''DATASET_DIR = PROJECT_DIR.parent / (
    "a-comprehensive-dataset-of-pattern-electroretinograms-for-ocular-"
    "electrophysiology-research-the-perg-ioba-dataset-1.0.0"
)'''
DATA_NEW = '''# PERG-IOBA v1.0.0 from PhysioNet; override the location with the PERG_IOBA_DIR environment variable.
DATASET_DIR = Path(os.environ.get("PERG_IOBA_DIR", PROJECT_DIR.parent / "data" / (
    "a-comprehensive-dataset-of-pattern-electroretinograms-for-ocular-"
    "electrophysiology-research-the-perg-ioba-dataset-1.0.0")))'''
def copy_code(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.py")):
        s = f.read_text(encoding="utf-8")
        for o, n in REPL: s = s.replace(o, n)
        if f.name == "config.py":
            assert s.count(DATA_OLD) == 1, f
            s = s.replace(DATA_OLD, DATA_NEW)
            s = s.replace("from pathlib import Path", "import os\nfrom pathlib import Path", 1)
        assert "Đề xuất" not in s and "Kế hoạch" not in s and "Phản biện" not in s, f
        (dst / f.name).write_text(HEADER + s, encoding="utf-8")
        compile(HEADER + s, str(dst / f.name), "exec")
    shutil.copy(src / "requirements.txt", dst / "requirements.txt")
def copy_results(src, dst):
    n = 0
    for f in src.rglob("*"):
        if f.is_file() and "figs" not in f.relative_to(src).parts and f.suffix in (".json", ".csv", ".txt"):
            t = dst / f.relative_to(src); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t); n += 1
    return n
copy_code(SRC_B / "code", OUT / "beam_perg" / "code")
copy_code(SRC_I / "code", OUT / "iota" / "code")
nb = copy_results(SRC_B / "results", OUT / "beam_perg" / "results")
ni = copy_results(SRC_I / "results", OUT / "iota" / "results")
(OUT / "graphical_abstract").mkdir(exist_ok=True)
shutil.copy(ROOT / "manuscript_BSPC" / "v15" / "graphical_abstract" / "graphical_abstract.png", OUT / "graphical_abstract" / "graphical_abstract.png")
(OUT / "data").mkdir(exist_ok=True)
for name in ["README.md", "LICENSE", "CITATION.cff", ".gitignore", "requirements.txt", "data_README.md"]:
    tgt = OUT / ("data/README.md" if name == "data_README.md" else name)
    shutil.copy(Path(sys.argv[2]) / name, tgt)
tot = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print("results files:", nb, ni, "| total MB:", round(tot / 1e6, 2))
for p in sorted(OUT.rglob("*")):
    if p.is_dir() and len(p.relative_to(OUT).parts) <= 2: print(" ", p.relative_to(OUT))

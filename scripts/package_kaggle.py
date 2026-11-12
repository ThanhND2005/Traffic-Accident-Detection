"""Package only the maintained code/config/docs, excluding credentials and large data."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(output=None):
    output = Path(output) if output else ROOT / "results/traffic-accident-kaggle-code.zip"
    files = [ROOT / name for name in ["setup.py", "requirements-kaggle.txt", "requirements.txt",
        "docs/toi-uu-tai-nan-kaggle.md", "docs/results_report.md", "demo/app.py"]]
    files.extend(ROOT.glob("docs/*.md"))
    files.extend(ROOT.glob("scripts/*.py"))
    files.extend(ROOT.glob("src/**/*.py"))
    files.extend(ROOT.glob("configs/*.yaml"))
    files.extend(ROOT.glob("configs/*.example.*"))
    files.extend(p for p in ROOT.glob("notebooks/*.ipynb") if p.name[:2] in {"00","04","05","06","07","08","09"})
    files.extend(ROOT / "scripts" / name for name in ["prepare_video_manifest.py", "collect_validation.py",
        "evaluate.py", "notebook_setup.py", "build_kaggle_notebooks.py", "package_kaggle.py"])
    files.extend(ROOT.glob("tests/test*.py"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(set(files)):
            if file.is_file():
                archive.write(file, file.relative_to(ROOT).as_posix())
    print(f"Packaged {len(set(files))} code/config/document files: {output} ({output.stat().st_size:,} bytes)")
    return output


if __name__ == "__main__":
    package()

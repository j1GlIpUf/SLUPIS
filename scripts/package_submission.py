"""Упаковать проверенные автономные сборки и материалы SLUPIS для сдачи."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify_macos(path):
    with ZipFile(path) as archive:
        names = set(archive.namelist())
        if not {"SLUPIS.app/Contents/MacOS/SLUPIS", "SLUPIS.app/Contents/Info.plist"} <= names:
            raise ValueError("В архиве macOS отсутствует запускаемый SLUPIS.app.")


def sources():
    for name in (".gitignore", "README.md", "report.md", "SLUPIS.spec", "requirements.txt",
                 "requirements-desktop.txt", "requirements-build.txt", "requirements-report.txt"):
        yield ROOT / name
    for directory in ("desktop", "src", "data", "tests", "results/historical", "scripts", ".github/workflows"):
        yield from sorted(
            item for item in (ROOT / directory).rglob("*")
            if item.is_file() and not any(part.startswith(".") or part == "__pycache__"
                                         for part in item.relative_to(ROOT / directory).parts)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True, help="Готовый SLUPIS.exe.")
    parser.add_argument("--macos", type=Path, required=True, help="ZIP со SLUPIS.app, созданный ditto.")
    parser.add_argument("--report", type=Path, default=ROOT / "dist" / "report")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "SLUPIS-сдача.zip")
    args = parser.parse_args()
    required = (args.windows, args.macos, args.report / "project.ipynb", args.report / "project.html")
    for path in required:
        if not path.is_file():
            parser.error(f"Отсутствует файл {path}")
    with args.windows.open("rb") as executable:
        if executable.read(2) != b"MZ":
            parser.error("Файл Windows не является исполняемым PE.")
    verify_macos(args.macos)

    prefix = "SLUPIS/"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(args.windows, prefix + "Приложение/SLUPIS.exe", compress_type=ZIP_STORED)
            archive.write(args.macos, prefix + "Приложение/SLUPIS-macOS-arm64.zip", compress_type=ZIP_STORED)
            archive.write(args.report / "project.ipynb", prefix + "notebooks/project.ipynb")
            archive.write(args.report / "project.html", prefix + "project.html")
            for path in sources():
                archive.write(path, prefix + path.relative_to(ROOT).as_posix())
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

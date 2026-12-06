"""PyInstaller build for native Windows x64 and macOS arm64."""

import sys
from pathlib import Path

root = Path(SPECPATH).resolve()
diagnostics = sorted((root / "results" / "historical").glob("heston_*.csv"))
data = [(str(path), "data") for path in sorted((root / "data").glob("*.csv"))]
data += [(str(path), "results/historical") for path in diagnostics]

a = Analysis(
    [str(root / "desktop" / "__main__.py")],
    pathex=[str(root)],
    datas=data,
    excludes=["IPython", "jupyter", "matplotlib", "notebook", "pyarrow", "pytest", "tkinter"],
)
pyz = PYZ(a.pure)

if sys.platform == "darwin":
    executable = EXE(
        pyz, a.scripts, [], exclude_binaries=True,
        name="SLUPIS", console=False, upx=False, target_arch="arm64",
    )
    collection = COLLECT(executable, a.binaries, a.datas, name="SLUPIS", upx=False)
    app = BUNDLE(
        collection,
        name="SLUPIS.app",
        bundle_identifier="ru.slupis.desktop",
        version="1.0.0",
        info_plist={"CFBundleDevelopmentRegion": "ru", "NSHighResolutionCapable": True},
    )
elif sys.platform == "win32":
    executable = EXE(pyz, a.scripts, a.binaries, a.datas, name="SLUPIS", console=False, upx=False)
else:
    raise RuntimeError("Сборка предусмотрена для Windows x64 и macOS Apple Silicon.")

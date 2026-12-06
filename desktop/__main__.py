"""Запуск из исходников и точка входа PyInstaller."""

import argparse
from pathlib import Path

from desktop.main import Terminal, application


def main():
    parser = argparse.ArgumentParser(description="SLUPIS · Range Accrual")
    parser.add_argument("--smoke-test", type=Path, metavar="JSON", help=argparse.SUPPRESS)
    args = parser.parse_args()
    app = application([])
    window = Terminal()
    window.show()
    if args.smoke_test is not None:
        from desktop.smoke import run
        run(app, window, args.smoke_test)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

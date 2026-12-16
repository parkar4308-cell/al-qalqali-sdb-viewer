from pathlib import Path
import importlib
import sys

MODULES = [
    ("ee", "earthengine-api"),
    ("rasterio", "rasterio"),
    ("pyproj", "pyproj"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("scipy", "scipy"),
    ("requests", "requests"),
]


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    for mod_name, pkg_name in MODULES:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"{pkg_name} ({mod_name}): {ver}")

    cred_path = Path.home() / ".config" / "earthengine" / "credentials"
    print(f"EE credentials path: {cred_path}")
    print(f"EE credentials exist: {cred_path.exists()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

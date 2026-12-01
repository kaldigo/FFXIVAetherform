"""Build the plugin-only Dalamud release. Body data stays in pluginConfigs."""
from solver_package import add_solver
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

tag = sys.argv[1]
root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else root / "artifacts"
out.mkdir(exist_ok=True)
build = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else root / "src/bin/Release/net10.0-windows"
manifest = json.loads((build / "Aetherform.json").read_text(encoding="utf-8"))
repo = manifest["RepoUrl"]
url = f"{repo}/releases/download/{tag}/Aetherform.zip"
manifest.update(AssemblyVersion=tag.removeprefix("v"),
                IconUrl=f"https://raw.githubusercontent.com/kaldigo/FFXIVAetherform/{tag}/assets/icon.png",
                DownloadLinkInstall=url, DownloadLinkUpdate=url, DownloadLinkTesting=url,
                Changelog="Adds analysis-aware 1x runtime refits with native model export, updated vanilla-to-Aetherform fallback mapping, and shared movement conversion. Generated Penumbra mods now use Sizes and Options tabs; sizes include Hip Dips/Soft Butt, and selectable customization choices use [AL]. Source option menus are replaced by the selected appearance. The optional checked runtime downloads once; existing fitting stays available during setup and offline. Seven validated source analyses are bundled; other items use the updated existing solver.")
package = out / "Aetherform.zip"
with ZipFile(package, "w", ZIP_DEFLATED) as archive:
    add_solver(archive, root, build)
    archive.writestr("Aetherform.json", json.dumps(manifest))
    archive.write(root / "assets/icon.png", "images/icon.png")
    archive.write(build / "runtime-refit.json", "runtime-refit.json")
    for name in ("Aetherform.dll", "Aetherform.deps.json", "AetherglassUI.dll"):
        archive.write(build / name, name)
with ZipFile(package) as archive:
    assert archive.testzip() is None
    assert not any(p.startswith("tools/") or p.endswith((".py", ".pyc")) for p in archive.namelist())
(out / "pluginmaster.json").write_text(json.dumps([manifest], indent=2) + "\n", encoding="utf-8")
(out / "SHA256SUMS.txt").write_text(f"{hashlib.sha256(package.read_bytes()).hexdigest()}  Aetherform.zip\n")

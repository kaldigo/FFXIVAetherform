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
runtime_descriptor = json.loads((build / "runtime-refit.json").read_text(encoding="utf-8"))
if runtime_descriptor != json.loads((root / "assets/refit-runtime-release.json").read_text(encoding="utf-8")):
    raise ValueError("Packaged runtime pointer differs from the validated runtime release")
repo = manifest["RepoUrl"]
url = f"{repo}/releases/download/{tag}/Aetherform.zip"
manifest.update(AssemblyVersion=tag.removeprefix("v"),
                IconUrl=f"https://raw.githubusercontent.com/kaldigo/FFXIVAetherform/{tag}/assets/icon.png",
                DownloadLinkInstall=url, DownloadLinkUpdate=url, DownloadLinkTesting=url,
                Changelog="Promotes the current testing feature set to stable: automatic garment analysis and the 1x runtime refit pipeline, standardized Penumbra size/options groups, corrected refit folder placement, and the updated wardrobe and preview controls. Fixes valid skin texture charts being overwritten at physical seams, including the Exarchic shoulder and Summer top/trunks boundaries. Uses the verified 0.4.0.66 refit runtime. Existing fits are retained; regenerate affected fits to apply the UV correction. Some garment clipping and movement issues remain under investigation; this release does not claim full fit acceptance.")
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

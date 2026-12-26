"""Packs the project into one script for Kaggle: kaggle/out/script.py and kernel-metadata.json.

If the queue for a batch run is long: `kaggle kernels push -p kaggle/out --no-run`, then open the notebook in the
browser, turn the session on and press Run All. An interactive session got its T4 at once.
"""

import base64
import io
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "out"
METADATA = {
    "id": "manpreetsingh05/tiny-triton-gpu-tests",
    "title": "tiny-triton-gpu-tests",
    "code_file": "script.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "false",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}


def main():
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in ("tiny_triton", "examples", "demos", "tests", "scripts"):
            for path in sorted((ROOT / folder).glob("*.py")):
                archive.write(path, path.relative_to(ROOT))
        for name in ("pyproject.toml", "README.md", "kaggle/results/results.json"):
            archive.write(ROOT / name, name)
    script = (ROOT / "kaggle" / "run.py").read_text()
    text = base64.b64encode(packed.getvalue()).decode()
    assert script.count('ARCHIVE = ""') == 1
    OUT.mkdir(exist_ok=True)
    (OUT / "script.py").write_text(script.replace('ARCHIVE = ""', f'ARCHIVE = "{text}"'))
    (OUT / "kernel-metadata.json").write_text(json.dumps(METADATA, indent=2))
    print(f"wrote {OUT / 'script.py'}, {len(text) // 1024} KB packed")


if __name__ == "__main__":
    main()

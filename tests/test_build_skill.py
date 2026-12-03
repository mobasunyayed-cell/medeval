import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_skill", ROOT / "scripts" / "build_skill.py")
build_skill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_skill)


def test_zip_is_lightweight_and_clean(tmp_path):
    out = tmp_path / "skill.zip"
    names = build_skill.build(out)
    assert "SKILL.md" in names and "src/medeval/cli.py" in names
    assert not any(".git/" in n or "__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any(n.startswith("runs/") for n in names)
    assert out.stat().st_size < 400_000


def test_skill_md_has_frontmatter():
    text = (ROOT / "skill" / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\nname: medeval\n") and "description:" in text.split("---")[1]


def test_no_anthropic_build_removes_the_provider(tmp_path):
    out = tmp_path / "lite.zip"
    build_skill.build(out, no_anthropic=True)
    with zipfile.ZipFile(out) as archive:
        archive.extractall(tmp_path / "pkg")
        models = archive.read("src/medeval/models.py").decode()
    assert "AnthropicModel" not in models and "ANTHROPIC_API_KEY" not in models
    code = (
        "from medeval.models import make_model, ModelError\n"
        "try:\n    make_model('anthropic:x')\nexcept ModelError as e:\n    print('refused', e)\n"
        "print(make_model('random').name)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": str(tmp_path / "pkg" / "src"), "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "refused unknown model spec" in result.stdout and "random:0" in result.stdout, (
        result.stdout + result.stderr
    )

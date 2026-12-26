"""Tests de lo que se publica: el README no tiene links rotos, GitHub Actions instala las mismas
versiones y la demo solo se sube a Pages cuando el repo es público."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
LINK = re.compile(r"\]\(([^)\s]+)\)")  # [texto](destino) y ![imagen](destino)


def pins(path: Path) -> dict[str, str]:
    """Las versiones fijas de un requirements: {"torch": "2.15.0+cpu", ...}."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = (part.strip() for part in line.split("=="))
            found[name.lower()] = version
    return found


def test_ci_uses_the_same_versions():
    """Los tests en GitHub: todo lo de requirements.txt, con PyTorch solo CPU (unos 200 MB en
    vez de 3 GB)."""
    ci, local = pins(ROOT / "requirements-ci.txt"), pins(ROOT / "requirements.txt")
    assert ci.keys() == local.keys()
    for name, version in ci.items():
        assert version.split("+")[0] == local[name].split("+")[0], name
    assert ci["torch"].endswith("+cpu")
    assert "download.pytorch.org/whl/cpu" in (ROOT / "requirements-ci.txt").read_text()


def test_the_tests_workflow_installs_the_ci_requirements():
    text = (WORKFLOWS / "tests.yml").read_text(encoding="utf-8")
    assert "requirements-ci.txt" in text
    assert "ruff check" in text and "pytest" in text


def test_the_demo_goes_to_pages_only_when_the_repo_is_public():
    text = (WORKFLOWS / "demo.yml").read_text(encoding="utf-8")
    assert "!github.event.repository.private" in text  # Pages gratis: solo repos públicos
    assert "web/build.py" in text
    assert f"pygbag=={pins(ROOT / 'requirements.txt')['pygbag']}" in text


def test_readme_shows_the_duel_and_the_commentator():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    links = LINK.findall(text)
    assert "docs/media/duel-parque.gif" in links
    assert "docs/media/critic-lap.png" in links
    assert "## Resumen en español" in text


def exists(link: str) -> bool:
    """¿Está el archivo del link? `docs/experiments/` lo arma exportar.py en el repo público con
    los resúmenes de `docs/experiments/p03_*.md` del taller: en el taller se busca ahí."""
    if (ROOT / link).exists():
        return True
    experiments = "docs/experiments/"
    if link.startswith(experiments):
        workshop = ROOT.parents[1] / "experimentos"
        name = link.removeprefix(experiments)
        return workshop.is_dir() and (name == "" or (workshop / name).exists())
    return False


def test_readme_links_point_to_files_that_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    local = [
        link.split("#")[0]
        for link in LINK.findall(text)
        if not link.startswith(("http://", "https://", "#", "mailto:"))
    ]
    assert local  # el README tiene que mostrar algo del repo
    missing = [link for link in local if not exists(link)]
    assert not missing, missing


def test_readme_does_not_claim_the_critic_predicts():
    """El crítico cae antes del choque en una carrera: eso es lo medido, no que "lo vio venir"
    (revisión de la etapa 5)."""
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for claim in ("saw the crash coming", "vio venir", "predicts crashes", "predice"):
        assert claim not in text, claim

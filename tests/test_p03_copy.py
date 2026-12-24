"""El simulador del P3 es una copia exacta del P1: mismo mundo, garantizado.

Si alguien cambia la copia (o el original), estos tests avisan. Los cambios al simulador se
hacen en el P1 y se vuelven a copiar. En el repo público del P3 no está la carpeta del P1:
ahí estos tests se saltean.
"""

from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]  # proyectos/p03_refuerzo
P01 = Path(__file__).resolve().parents[2] / "p01_autos"
FIX = "Los cambios al simulador se hacen en el P1 y se vuelven a copiar."


def files_of(folder: Path) -> dict[str, bytes]:
    """Los archivos de una carpeta (ruta relativa -> contenido), sin cachés de Python."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


@pytest.fixture
def p01():
    if not P01.is_dir():
        pytest.skip("acá no está la carpeta del P1 (repo público): no hay con qué comparar")
    return P01


def test_autos_is_an_exact_copy_of_p01(p01):
    original, copy = files_of(p01 / "autos"), files_of(HERE / "autos")
    missing = sorted(original.keys() - copy.keys())
    extra = sorted(copy.keys() - original.keys())
    assert not missing, f"a la copia le faltan {missing}. {FIX}"
    assert not extra, f"la copia tiene archivos que el P1 no tiene: {extra}. {FIX}"
    different = sorted(name for name in original if original[name] != copy[name])
    assert not different, f"estos archivos difieren del P1: {different}. {FIX}"


def test_champion_is_the_p01_one(p01):
    name = "parque-gen29.npz"
    original = (p01 / "champions" / name).read_bytes()
    copy = HERE / "champions" / name
    assert copy.is_file(), f"falta champions/{name}. {FIX}"
    assert copy.read_bytes() == original, f"champions/{name} difiere del P1. {FIX}"


def test_the_page_around_the_demo_looks_the_same_in_both_projects(p01):
    """El estilo y los botones de la página (web/page/) son los del P1; cambia solo el texto."""
    for name in ("page.css", "page.js"):
        original = (p01 / "web" / "page" / name).read_bytes()
        assert (HERE / "web" / "page" / name).read_bytes() == original, f"{name} difiere. {FIX}"

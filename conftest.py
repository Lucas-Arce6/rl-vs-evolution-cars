"""Configuración de pytest para el Proyecto 3.

Que este archivo exista hace que pytest agregue esta carpeta al path: así los tests pueden hacer
`import autos` (la copia del simulador del Proyecto 1) e `import rl` (lo nuevo).
"""

import pytest

from rl import lang


@pytest.fixture(autouse=True)
def run_in_a_scratch_folder(tmp_path, monkeypatch):
    """Cada test corre parado en su propia carpeta temporal.

    Los programas guardan en rutas relativas a donde se los corre (`runs/p03/`,
    `checkpoints/p03/`): así un test nunca pisa resultados de verdad.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def back_to_spanish():
    """El idioma de la ventana es uno para todo el programa: cada test lo deja como estaba."""
    yield
    lang.use("es")

r"""Arma la demo web con pygbag: junta solo lo que corre en el navegador y lo empaqueta.

pygbag empaqueta la carpeta entera donde está main.py. La del proyecto tiene tests, GIFs,
documentos y todo lo de entrenar a PPO (PyTorch, Stable-Baselines3, Gymnasium), que en el
navegador no existe. Así que primero se arma una carpeta aparte con lo justo para el cara a cara:
el paquete `autos` (con su fuente), los módulos de `rl/` que usa el cara a cara, los dos rivales
de `champions/` y `web/main.py`. Después pygbag la convierte en una página: `build/web/`, con un
index.html y un .apk (un zip con el código) que se suben tal cual a cualquier hosting estático.

Es la misma receta que la demo del Proyecto 1 (`neuroevolution-cars/web/build.py`).

Correr desde la carpeta neural_networks, con el entorno .venv activado:
    python proyectos/p03_refuerzo/web/build.py           # arma proyectos/p03_refuerzo/build/...
    python proyectos/p03_refuerzo/web/build.py --serve   # la arma y la sirve en localhost:8000
La primera vez pygbag baja su motor (Python compilado a WebAssembly) y lo guarda en caché.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent  # proyectos/p03_refuerzo
BUILD = PROJECT / "build"  # fuera de git
APP = BUILD / "duelo-web"  # la carpeta que empaqueta pygbag (su nombre es el del .apk)
TITLE = "RL vs evolution cars"
# Lo de rl/ que usa el cara a cara. Nada de training, env ni vec_env: esos importan PyTorch,
# SB3 o Gymnasium (un test arma la demo y la corre con esos tres bloqueados).
RL_MODULES = (
    "__init__",
    "config",
    "critic",
    "duel",
    "evaluation",
    "pilot",
    "storage",
    "theme",
    "render_duel",
)
RIVALS = ("duelo-evolucion.npz", "duelo-ppo.npz")


def sources() -> list[Path]:
    """Los archivos del proyecto que viajan al navegador (menos main.py, que cambia de lugar)."""
    files = [p for p in (PROJECT / "autos").rglob("*") if p.is_file()]
    files = [p for p in files if "__pycache__" not in p.parts]
    files += [PROJECT / "rl" / f"{name}.py" for name in RL_MODULES]
    files += [PROJECT / "champions" / name for name in RIVALS]
    return files


def stage(into: Path = APP) -> list[str]:
    """Copia a `into` lo que necesita el navegador. Devuelve las rutas copiadas.

    Lo de antes se borra (lo que se sacó del proyecto no tiene que quedar en la página),
    salvo `build/`, donde pygbag deja la página armada y su caché de lo que bajó de internet.
    Por las dudas, solo vacía una carpeta que ya es una demo armada (tiene main.py) o que
    está dentro de build/: nunca otra carpeta por error. Si falta un archivo (un rival, la
    fuente), falla acá, en la compu, y no con una página en blanco.
    """
    mine = into.resolve().is_relative_to(BUILD.resolve()) or (into / "main.py").is_file()
    if into.exists() and any(into.iterdir()) and not mine:
        raise ValueError(f"{into} no es una demo armada: no la vacío")
    for old in into.glob("*") if into.exists() else []:
        if old.name == "build":
            continue
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()
    copied = []
    for source in sources():
        relative = source.relative_to(PROJECT)
        (into / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, into / relative)  # FileNotFoundError si falta: mejor acá
        copied.append(relative.as_posix())
    shutil.copy2(PROJECT / "web" / "main.py", into / "main.py")
    copied.append("main.py")
    return sorted(copied)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arma la demo web con pygbag.")
    parser.add_argument("--serve", action="store_true", help="servirla en localhost:8000")
    args = parser.parse_args(argv)
    copied = stage()
    print(f"Junté {len(copied)} archivos en {APP}")
    # --ume_block 0: arranca sola, sin esperar un clic (pygbag lo pide por si hay sonido; acá
    # no hay).
    command = [sys.executable, "-m", "pygbag", "--title", TITLE, "--ume_block", "0"]
    command += [] if args.serve else ["--build"]
    subprocess.run([*command, str(APP)], check=True)
    if not args.serve:
        print(f"Lista en {APP / 'build' / 'web'}")


if __name__ == "__main__":
    main()

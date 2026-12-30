r"""Arma la demo web con pygbag: junta solo lo que corre en el navegador y lo empaqueta.

pygbag empaqueta la carpeta entera donde está main.py. La del proyecto tiene tests, GIFs,
documentos y todo lo de entrenar a PPO (PyTorch, Stable-Baselines3, Gymnasium), que en el
navegador no existe. Así que primero se arma una carpeta aparte con lo justo para el cara a cara:
el paquete `autos` (con su fuente), los módulos de `rl/` que usa el cara a cara, los dos rivales
de `champions/` y `web/main.py`. pygbag la convierte en una página con la pista sola, sin una
palabra de qué es. Por eso va adentro de otra, `web/page/`, que la presenta: qué es, quién la hizo,
cómo viene cada uno, lo que espera cobrar PPO y los botones.

Queda todo en `build/site/`, que se sube tal cual a cualquier hosting estático:
    index.html, page.css, page.js, laps.json, las fuentes y preview.png   la página (web/page/)
    play/                                                                 la carrera (de pygbag)

Es la misma receta que la demo del Proyecto 1 (`neuroevolution-cars/web/build.py`).

Correr desde la carpeta del repo, con el entorno .venv activado:
    python web/build.py           # arma build/site
    python web/build.py --serve   # la arma y la sirve en 127.0.0.1:8000
La primera vez pygbag baja su motor (Python compilado a WebAssembly) y lo guarda en caché.
"""

import argparse
import shutil
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent  # rl-vs-evolution-cars
BUILD = PROJECT / "build"  # fuera de git
APP = BUILD / "duelo-web"  # la carpeta que empaqueta pygbag (su nombre es el del .apk)
SITE = BUILD / "site"  # la página terminada: esto se publica
PAGE = PROJECT / "web" / "page"
PREVIEW = PROJECT / "docs" / "media" / "preview.png"  # la imagen al compartir el link
FONT = PROJECT / "autos" / "fonts" / "Barlow-Medium.ttf"
PORT = 8000
TITLE = "RL vs evolution cars"
# Lo de rl/ que usa el cara a cara. Nada de training, env ni vec_env: esos importan PyTorch,
# SB3 o Gymnasium (un test arma la demo y la corre con esos tres bloqueados).
RL_MODULES = (
    "__init__",
    "config",
    "critic",
    "duel",
    "evaluation",
    "lang",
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


def assemble(play: Path, site: Path = SITE) -> list[str]:
    """Junta la página (web/page/) y la carrera que armó pygbag (`play`). Devuelve las rutas.

    La carpeta se arma de cero cada vez; como en `stage`, nunca vacía una que no sea de la demo.
    """
    if not (play / "index.html").is_file():
        raise FileNotFoundError(f"pygbag no dejó la carrera en {play}")
    if site.exists():
        if not (site.resolve().is_relative_to(BUILD.resolve()) or (site / "play").is_dir()):
            raise ValueError(f"{site} no es una demo armada: no la vacío")
        shutil.rmtree(site)
    shutil.copytree(PAGE, site)
    # Barlow viaja con autos/: acá se le suma a la página, con su licencia al lado.
    shutil.copy2(FONT, site / "fonts" / FONT.name)
    shutil.copy2(FONT.with_name("OFL.txt"), site / "fonts" / "Barlow-OFL.txt")
    shutil.copy2(PREVIEW, site / PREVIEW.name)
    shutil.copytree(play, site / "play")
    return sorted(p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file())


def serve(site: Path = SITE, port: int = PORT) -> None:
    """La sirve en esta compu. Con 127.0.0.1 y no "localhost": con ese nombre, pygbag busca
    Python en la compu en vez de bajarlo de internet, y no lo encuentra."""
    handler = partial(SimpleHTTPRequestHandler, directory=str(site))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"La demo está en http://127.0.0.1:{port} (Ctrl+C para cortar)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arma la demo web con pygbag.")
    parser.add_argument("--serve", action="store_true", help=f"servirla en 127.0.0.1:{PORT}")
    args = parser.parse_args(argv)
    copied = stage()
    print(f"Junté {len(copied)} archivos en {APP}")
    # --ume_block 0: arranca sola, sin esperar un clic (pygbag lo pide por si hay sonido; acá
    # no hay).
    command = [sys.executable, "-m", "pygbag", "--title", TITLE, "--ume_block", "0", "--build"]
    subprocess.run([*command, str(APP)], check=True)
    assemble(APP / "build" / "web")
    print(f"Lista en {SITE}")
    if args.serve:
        serve()


if __name__ == "__main__":
    main()

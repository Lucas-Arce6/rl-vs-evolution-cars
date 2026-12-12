"""Grabar GIF o MP4 con el mismo dibujo de la ventana: cada cuadro se le pasa a ffmpeg.

Es lo mismo que hace el `record.py` del P1 (acá va copiado, así la carpeta del P3 se copia sola
a su repo). Nada de edición aparte: los cuadros salen del mismo dibujo que se ve al correr el
programa, y ffmpeg solo los junta en un archivo.

Hace falta ffmpeg (en Windows: `winget install ffmpeg`). No es una librería de Python: es un
programa aparte, así que no va en requirements.txt.
"""

import os
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import pygame


def ffmpeg_command(path: Path, size: tuple[int, int], fps: int, ffmpeg: str = "ffmpeg") -> list:
    """La orden para ffmpeg: recibe cuadros RGB crudos por la entrada y escribe GIF o MP4.

    GIF: una paleta de 256 colores calculada sobre toda la toma (así no titila de un cuadro a
    otro) y, en cada cuadro, solo se guarda el rectángulo que cambió: con dos autos en una pista
    quieta, eso es lo que mantiene chico el GIF. MP4: H.264 en yuv420p, el formato que acepta
    cualquier red social.
    """
    width, height = size
    head = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    head += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if path.suffix == ".gif":
        palette = (
            "split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        return [*head, "-filter_complex", palette, "-loop", "0", str(path)]
    if path.suffix == ".mp4":
        h264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p"]
        return [*head, *h264, "-movflags", "+faststart", str(path)]
    raise ValueError(f"{path.name}: solo sé escribir .gif y .mp4")


def find_ffmpeg() -> str:
    """Dónde está ffmpeg. Si no está instalado, corta con cómo instalarlo."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit(
            "No encuentro ffmpeg, que hace falta para grabar. En Windows: winget install ffmpeg "
            "(y abrí otra terminal)"
        )
    return ffmpeg


def scaled_size(size: tuple[int, int], width: int) -> tuple[int, int]:
    """El tamaño achicado a `width` de ancho (nunca agrandado), con alto y ancho pares (el MP4
    no acepta impares)."""
    w, h = size
    if w <= width:
        return w - w % 2, h - h % 2
    height = round(h * width / w)
    return width - width % 2, height - height % 2


def write(frames: Iterable[pygame.Surface], path: Path, fps: int, width: int, ffmpeg: str) -> int:
    """Achica cada cuadro a `width` y se lo pasa a ffmpeg. Devuelve cuántos cuadros fueron.

    ffmpeg escribe primero a un archivo de paso (`a.part.gif`) y recién al final, si todo salió
    bien, ese archivo pasa a llamarse `path`. Así, si algo se corta a mitad de camino (ffmpeg
    falla, la toma tira un error, Ctrl-C), el GIF bueno que hubiera queda intacto y no aparece
    uno a medias con el nombre final.

    Si ffmpeg se muere, escribirle da error: BrokenPipeError en Linux y OSError (errno 22) en
    Windows. Se deja de escribir, se espera a ver con qué código terminó y se avisa.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.part{path.suffix}")
    process = None
    count = 0
    complete = False  # la toma terminó entera y ffmpeg recibió todos los cuadros
    try:
        for frame in frames:
            if process is None:  # el tamaño sale del primer cuadro
                size = scaled_size(frame.get_size(), width)
                process = subprocess.Popen(
                    ffmpeg_command(part, size, fps, ffmpeg), stdin=subprocess.PIPE
                )
            small = pygame.transform.smoothscale(frame, size) if size != frame.get_size() else frame
            try:
                process.stdin.write(pygame.image.tobytes(small, "RGB"))
            except OSError:  # ffmpeg ya terminó: abajo se ve con qué código
                break
            count += 1
        else:
            complete = True
    finally:
        code = None
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
            code = process.wait()
        if not (complete and code == 0):
            part.unlink(missing_ok=True)
    if process is None:
        raise RuntimeError(f"la toma de {path.name} no tiene ningún cuadro")
    if not complete or code != 0:
        raise RuntimeError(f"ffmpeg falló al escribir {path} (código {code})")
    os.replace(part, path)
    return count

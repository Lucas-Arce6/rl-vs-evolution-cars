"""La grabación del GIF: la orden para ffmpeg, el tamaño achicado y qué pasa si algo falla."""

import shutil
import sys

import pygame
import pytest

from rl.recording import ffmpeg_command, scaled_size, write

FFMPEG = shutil.which("ffmpeg")


def test_ffmpeg_command(tmp_path):
    gif = ffmpeg_command(tmp_path / "a.gif", (1100, 688), 20)
    assert "palettegen" in " ".join(gif) and "-loop" in gif
    assert gif[gif.index("-s") + 1] == "1100x688" and gif[gif.index("-r") + 1] == "20"
    mp4 = ffmpeg_command(tmp_path / "a.mp4", (1100, 688), 30)
    assert "libx264" in mp4 and "yuv420p" in mp4
    with pytest.raises(ValueError, match=".avi"):
        ffmpeg_command(tmp_path / "a.avi", (1100, 688), 20)


def test_scaled_size():
    assert scaled_size((1280, 800), 1100) == (1100, 688)
    assert scaled_size((641, 401), 1100) == (640, 400)  # no agranda; alto y ancho pares


def frames(n):
    for _ in range(n):
        yield pygame.Surface((64, 40))


def test_failed_ffmpeg_keeps_the_old_file(tmp_path):
    """Si ffmpeg falla, el GIF bueno que había queda intacto y no queda basura."""
    old = tmp_path / "a.gif"
    old.write_bytes(b"el bueno")
    # Python hace de un "ffmpeg" que falla: no entiende la opción -y y sale con error.
    with pytest.raises(RuntimeError, match="ffmpeg"):
        write(frames(3), old, 20, 64, ffmpeg=sys.executable)
    assert old.read_bytes() == b"el bueno"
    assert list(tmp_path.iterdir()) == [old]


def test_no_frames(tmp_path):
    with pytest.raises(RuntimeError, match="ningún cuadro"):
        write(frames(0), tmp_path / "a.gif", 20, 64, ffmpeg=sys.executable)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(FFMPEG is None, reason="sin ffmpeg no se puede grabar")
def test_cut_midway_leaves_nothing(tmp_path):
    """Si la toma se corta a mitad de camino, no queda un GIF a medias con el nombre final."""

    def cut():
        yield from frames(5)
        raise KeyError("se cortó")

    with pytest.raises(KeyError):
        write(cut(), tmp_path / "a.gif", 20, 64, ffmpeg=FFMPEG)
    assert list(tmp_path.iterdir()) == []

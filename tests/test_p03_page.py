"""La página de la demo en un navegador de verdad: lo que solo se sabe midiéndola.

Un Chrome (o Edge) sin ventana abre una página en blanco, la sala de pruebas, que le va pidiendo
trabajos a este archivo: abrir la página en un marco del tamaño de un celular o de una compu, tocarla y
contestar con lo que midió. Es un control remoto con un solo botón: "hacé esto y contame". Sin librerías
nuevas: el navegador ya está en la compu y en las máquinas de GitHub. Donde no hay, estos tests se saltean.

La carrera es de mentira: un marco vacío con las mismas variables que deja la de verdad (la clase Page de
web/main.py), que cada test cambia a su gusto. La de verdad se prueba en test_p03_web.py.
"""

import functools
import importlib.util
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from autos.config import Config
from autos.track import Track

WEB = Path(__file__).resolve().parent.parent / "web"
PROGRAMS = ["google-chrome", "google-chrome-stable", "chromium", "chrome", "msedge"]
FOLDERS = [
    os.environ.get(name, "") for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
]
WINDOWS = ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("p03_web_build_page", WEB / "build.py")
PLAY = '<!doctype html><canvas id="canvas" width="940" height="800" style="width: 300px; outline: 1px solid" tabindex="0"></canvas>'

# Lo que corre en la sala de pruebas. `open` abre la página en un marco.
ROOM = r"""<!doctype html><meta charset="utf-8"><title>sala de pruebas</title><script>
const until = async (ask, what, ms = 15000) => {
  for (const end = performance.now() + ms; performance.now() < end; ) {
    const answer = ask();
    if (answer) return answer;
    await new Promise((done) => setTimeout(done, 15));
  }
  throw new Error(`esperaba ${what}`);
};
const pause = (ms) => new Promise((done) => setTimeout(done, ms));
// Una carrera a los 15 segundos: lo que contaría la de verdad.
const RACING = { race: 1, track: "parque", faster: false, paused: false, sensors: false, time: 15.24, over: false, winner: null,
  cars: [{ at: [300, 200], laps: 1.684, times: [9.483], out: null, seconds: 15.24 }, { at: [310, 260], laps: 1.659, times: [9.6], out: null, seconds: 15.24 }],
  first: 0, interval: 0.15, spot: [1, 0.659], expects: 69 };
const GREY = [107, 116, 122]; // el gris de la vuelta anotada
const ORANGE = [217, 105, 42];
const BLUE = [37, 125, 224];
const INK = [31, 36, 40];
// `racing`: con la carrera ya cargada. `calm`: como quien pidió menos movimiento.
// `notes: false`: sin la vuelta anotada.
// `before(page)`: corre adentro de la página antes que page.js.
const open = async ({ width = 1440, height = 900, lang = "es", framed = false, calm = false, racing = true,
  notes = true, before = () => {} } = {}) => {
  document.querySelector("iframe")?.remove();
  localStorage.clear(); // como alguien que entra por primera vez
  window.prepare = (page) => {
    if (framed) {
      page.document.documentElement.dataset.framed = "";
      page.document.head.insertAdjacentHTML("beforeend", "<style>:root { --frame-bar: 60px } body { padding-top: 60px }</style>"); // la barra
    }
    const media = page.matchMedia.bind(page);
    page.matchMedia = (query) => (query.includes("reduced-motion") ? { matches: calm } : media(query));
    if (!notes) page.fetch = () => Promise.reject(new Error("sin vuelta anotada"));
    before(page);
  };
  const box = Object.assign(document.createElement("iframe"), { width, height, src: `/app/index.html?lang=${lang}` });
  box.style.border = 0;
  document.body.append(box);
  await new Promise((done) => (box.onload = done));
  const page = box.contentWindow;
  const $ = (one) => page.document.querySelector(one);
  const $$ = (many) => [...page.document.querySelectorAll(many)];
  if (notes) await until(() => page.eval("notes"), "la vuelta anotada");
  const play = $("#demo").contentWindow;
  await until(() => play.document.querySelector("canvas"), "la carrera de mentira");
  // Lo que cuenta la carrera. Lo que la página le pide queda en `asked()`, y se lee una sola vez.
  const race = async (state = {}) => {
    play.demoState = JSON.stringify({ ...RACING, ...state });
    play.demoActions ??= "";
    play.demoReady = true;
    await until(() => page.eval("inside && seen.demoState") === play.demoState, "que la página se entere");
  };
  const asked = () => {
    const actions = (play.demoActions || "").trim();
    play.demoActions = "";
    return actions;
  };
  // Dónde hay de ese color en la tira: cuántos puntos, y de dónde a dónde (de 0 a 1 en cada sentido).
  const ink = (color) => {
    const { width: w, height: h } = $("#line");
    const { data } = $("#line").getContext("2d").getImageData(0, 0, w, h);
    const seen = { count: 0, left: 1, right: 0, top: 1, bottom: 0 };
    for (let i = 0; i < w * h; i++) {
      if (color.some((v, k) => Math.abs(v - data[i * 4 + k]) > 6) || data[i * 4 + 3] < 250) continue;
      const [x, y] = [(i % w) / w, Math.floor(i / w) / h];
      Object.assign(seen, { count: seen.count + 1, left: Math.min(seen.left, x), right: Math.max(seen.right, x), top: Math.min(seen.top, y), bottom: Math.max(seen.bottom, y) });
    }
    return seen;
  };
  if (racing) await race();
  await page.document.fonts.ready;
  return { page, $, $$, play, race, asked, ink };
};
(async () => {
  for (;;) {
    const { code } = await (await fetch("/room/next")).json();
    let answer;
    try {
      answer = { value: await new (async () => {}).constructor("open", code)(open) };
    } catch (error) {
      answer = { error: String(error?.stack ?? error) };
    }
    await fetch("/room/answer", { method: "POST", body: JSON.stringify(answer) });
  }
})();
</script>"""


@functools.cache
def road_of(track: str) -> np.ndarray:
    """`[y, x]`: dónde hay asfalto, con el borde pintado, en el dibujo de 940 x 800."""
    cfg = Config()
    y, x = np.mgrid[: cfg.window_height, : cfg.window_width - cfg.panel_width]
    points = np.column_stack([x.ravel(), y.ravel()]).astype(float)
    return Track.from_name(track, cfg).on_track(points).reshape(y.shape)


def find_browser() -> str | None:
    paths = [Path(folder) / one for folder in FOLDERS if folder for one in WINDOWS] + [Path(MAC)]
    found = [shutil.which(name) for name in PROGRAMS] + [str(p) for p in paths if p.is_file()]
    return next(filter(None, found), None)


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """`ask(código)`: lo corre en la sala de pruebas y devuelve lo que contestó."""
    program = find_browser()
    if program is None:
        pytest.skip("no hay Chrome ni Edge para mirar la página")
    # La página, armada como para publicarla, alrededor de una carrera de mentira.
    play = tmp_path_factory.mktemp("play")
    (play / "index.html").write_text(PLAY, encoding="utf-8")
    site = tmp_path_factory.mktemp("sitio") / "site"
    build.assemble(play, site)
    jobs: queue.Queue[str] = queue.Queue()
    answers: queue.Queue[dict] = queue.Queue()

    class Desk(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.partition("?")[0]
            file = site / path.removeprefix("/app/")
            if path == "/room":
                self.send(ROOM.encode(), "text/html; charset=utf-8")
            elif path == "/room/next":
                self.send(json.dumps({"code": jobs.get()}).encode(), "application/json")
            elif path == "/app/index.html":
                # La página tal cual, más un aviso a la sala antes de que arranque page.js.
                hook = "<script>parent.prepare(window)</script></head>"
                html = file.read_text(encoding="utf-8").replace("</head>", hook)
                self.send(html.encode(), "text/html; charset=utf-8")
            elif path.startswith("/app/") and file.is_file():
                self.send(file.read_bytes(), mimetypes.guess_type(file)[0] or "font/woff2")
            else:
                self.send(b"", "text/plain", 404)

        def do_POST(self) -> None:
            answers.put(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(b"", "text/plain")

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Desk)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    chrome = subprocess.Popen(
        [
            program,
            "--headless=new",
            "--hide-scrollbars",  # como en un celular: no ocupan ancho
            "--window-size=1960,1100",
            "--no-first-run",
            "--disable-gpu",
            f"--user-data-dir={tmp_path_factory.mktemp('chrome')}",
            *(["--no-sandbox"] if os.name == "posix" else []),
            f"http://127.0.0.1:{server.server_port}/room",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def run(code: str):
        jobs.put(code)
        try:
            answer = answers.get(timeout=60)
        except queue.Empty:
            pytest.fail("el navegador no contestó en un minuto")
        assert "error" not in answer, answer["error"]
        return answer.get("value")

    yield run
    chrome.terminate()
    try:
        chrome.wait(timeout=10)
    except subprocess.TimeoutExpired:
        chrome.kill()
    jobs.put("")  # el pedido que quedó esperando
    server.shutdown()


# --- La espera ------------------------------------------------------------------------------------
def test_the_lap_and_the_choices_are_there_before_python(ask):
    # Python tarda unos 15 segundos: la vuelta anotada se ve antes, y se puede elegir. Lo elegido larga al
    # llegar, aunque la carrera arranque en otra.
    seen = ask(
        """
        const { $, $$, race, asked, ink } = await open({ racing: false });
        const pressed = () => $$('[data-pick][aria-pressed="true"]').map((one) => one.dataset.pick).join(" ");
        const first = [pressed(), ink(GREY), ink(ORANGE).count, $("#painted").hidden, $("#pause").disabled, $("#value").hidden];
        $("[data-pick=costanera]").click();
        $("[data-pick=faster]").click();
        const chosen = [pressed(), $("#room").dataset.track, ink(GREY)];
        await race();
        const arrived = [asked(), pressed(), ink(ORANGE).count, $("#painted").hidden, $("#pause").disabled];
        await race({ race: 2, track: "costanera", faster: true, spot: [0, 0.01] });
        const racing = [pressed(), ink(ORANGE).count > 0];
        await race({ race: 3, track: "parque", faster: true, spot: [0, 0.01] }); // la siguiente larga sola
        return { first, chosen, arrived, racing, next: [pressed(), $("#room").dataset.track] };
        """
    )
    pressed, line, *others = seen["first"]
    assert pressed == "parque usual" and others == [0, True, True, True]
    assert line["count"] > 500 and line["left"] < 0.01 and line["right"] > 0.98
    pressed, track, other_line = seen["chosen"]
    assert (pressed, track) == ("costanera faster", "costanera") and other_line != line
    assert seen["arrived"] == ["costanera faster", "costanera faster", 0, False, False]
    assert seen["racing"] == ["costanera faster", True]
    assert seen["next"] == ["parque faster", "parque"]


def test_the_wait_lies_exactly_over_the_track(ask):
    # La grabación muestra la misma pista que después corre: la imagen no salta al terminar de cargar. Los
    # renglones de la espera miden --band y van sobre los botones, que mientras tanto no están.
    seen = ask(
        """
        const seen = [];
        for (const width of [1440, 768, 390]) {
          const waits = [];
          let done = 0;
          const before = (page) => (page.demoFrame = { wait: (box, kind) => { waits.push([box.id, kind]); return { done: () => done++, fail: () => {} }; } });
          const { page, $, race } = await open({ before, racing: false, width });
          const box = (one) => $(one).getBoundingClientRect();
          const [film, stage, under] = [box("#film"), box("#stage"), box(".under")];
          const band = parseFloat(page.getComputedStyle(page.document.documentElement).getPropertyValue("--band"));
          const loading = { film: [film.left - stage.left, film.top - stage.top, film.width - stage.width, film.height - stage.height - band],
            under: under.top - stage.bottom, buttons: $("#pause").checkVisibility({ visibilityProperty: true }), text: $("#loading").checkVisibility() };
          await race();
          seen.push({ ...loading, waits, done, after: $("#pause").checkVisibility({ visibilityProperty: true }) });
        }
        return seen;
        """
    )
    for one in seen:
        assert one.pop("film") == pytest.approx([0, 0, 0, 0], abs=0.5)
        assert one.pop("under") == pytest.approx(0, abs=0.5)
        assert one == {
            "waits": [["film", "python"]],
            "buttons": False,
            "text": False,
            "done": 1,
            "after": True,
        }


def test_if_it_does_not_start_the_page_says_so(ask):
    seen = ask(
        """
        // El reloj adelanta un minuto de golpe.
        const before = (page) => { const now = page.performance.now.bind(page.performance); let jump = 0; page.later = () => (jump = 61000); page.performance.now = () => now() + jump; };
        const { page, $ } = await open({ before, racing: false });
        page.later();
        await until(() => $("#loading a"), "que ofrezca la grabación");
        const spanish = $("#loading").textContent;
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "en" }));
        return [spanish, $("#loading").textContent, $("#loading a").href];
        """
    )
    assert seen == [
        "La demo no arrancó en este navegador. Mirá la grabación en GitHub",
        "The demo didn't start in this browser. Watch the recording on GitHub",
        "https://github.com/Lucas-Arce6/rl-vs-evolution-cars",
    ]


# --- Lo que se ve de la carrera ---------------------------------------------------------------------
def test_the_page_tells_the_race(ask):
    seen = ask(
        """
        const { $, race } = await open({});
        const painted = () => ["#lap", "#clock"].map((one) => $(one).textContent);
        const rows = () => [0, 1].map((i) => [".laps", ".gap"].map((one) => $(`#rival-${i} ${one}`).textContent).join(", "));
        const [evolution, ppo] = RACING.cars;
        const seen = { racing: [...painted(), ...rows()] };
        const silent = $("#result").textContent; // mientras corre no se dice nada
        await race({ time: 0.02, first: null, interval: 0, cars: [{ ...evolution, laps: 0, times: [] }, { ...ppo, laps: 0, times: [] }] });
        seen.start = [...painted(), ...rows()];
        await race({ time: 45, over: true, winner: 0, interval: 0.37, cars: [{ ...evolution, laps: 5.12 }, { ...ppo, laps: 5.08 }] });
        seen.won = [...painted(), ...rows()];
        seen.heard = [silent, $("#result").textContent];
        await race({ time: 7.1, over: true, winner: 1, first: 1, interval: null, cars: [{ ...evolution, laps: 0.7601, out: "crash", seconds: 6.9 }, { ...ppo, laps: 0.7649, out: "crash", seconds: 7.08 }] });
        seen.crashed = [...painted(), ...rows()];
        await race({ time: 20, first: 1, interval: null, cars: [{ ...evolution, laps: 0.76, out: "stall", seconds: 6.9 }, ppo] });
        seen.alone = [...painted(), ...rows()];
        await race({ time: 45, over: true, winner: null, first: null, interval: null });
        seen.tie = painted();
        return seen;
        """
    )
    assert seen == {
        "racing": [
            "Vuelta 2",
            "0:15,2 de 0:45",
            "1,68 vueltas, va primero",
            "1,66 vueltas, a 0,15 s",
        ],
        "start": ["Vuelta 1", "0:00,0 de 0:45", "0,00 vueltas, parejos", "0,00 vueltas, parejos"],
        "won": [
            "Ganó la evolución",
            "por 0,37 segundos",
            "5,12 vueltas, ganó por 0,37 s",
            "5,08 vueltas, a 0,37 s",
        ],
        "crashed": [
            "Ganó PPO",
            "Chocó más lejos",
            "0,76 vueltas, chocó a los 6,9 s",
            "0,76 vueltas, chocó a los 7,1 s",
        ],
        "alone": [
            "Vuelta 2",
            "0:20,0 de 0:45",
            "0,76 vueltas, afuera a los 6,9 s",
            "1,66 vueltas, va primero",
        ],
        "tie": ["Empate", ""],
        "heard": ["", "Ganó la evolución. por 0,37 segundos"],
    }


def test_the_faster_time_of_each_lap_is_marked(ask):
    seen = ask(
        """
        const { $$, race } = await open({});
        const times = () => [0, 1].map((i) => $$(`#rival-${i} li`).map((one) => (one.className ? "*" : "") + one.textContent));
        const [evolution, ppo] = RACING.cars;
        await race({ cars: [{ ...evolution, times: [9.483, 9.1, 8.7] }, { ...ppo, times: [9.6, 8.95] }] });
        const seen = [times()];
        await race({ race: 2, cars: [{ ...evolution, times: [] }, { ...ppo, times: [] }] });
        return [...seen, times()];
        """
    )
    # La tercera vuelta de la evolución no tiene con quién compararse todavía.
    assert seen == [[["*9,48 s", "9,10 s", "8,70 s"], ["9,60 s", "*8,95 s"]], [[], []]]


@pytest.mark.parametrize("width", [1440, 390])
def test_the_labels_follow_the_cars_and_never_cover_the_other_one(ask, width):
    # pygbag le da tamaño al dibujo una sola vez, y puede quedar chico: la página lo estira.
    seen = ask(
        f"""
        const {{ $, play, race }} = await open({{ width: {width} }});
        const canvas = play.document.querySelector("canvas").getBoundingClientRect();
        const stage = $("#stage").getBoundingClientRect();
        const k = stage.width / 940;
        const [evolution, ppo] = RACING.cars;
        // Cuánto queda entre cada auto y su cartelito: para arriba, negativo.
        const place = async (one, other) => {{
          await race({{ cars: [{{ ...evolution, at: one }}, {{ ...ppo, at: other }}] }});
          return [one, other].map(([x, y], i) => {{
            const box = $(`#tag-${{i}}`).getBoundingClientRect();
            const [middle, car] = [box.left + box.width / 2 - stage.left, stage.top + y * k];
            return [Math.round(middle - x * k), Math.round(box.bottom < car ? box.bottom - car : box.top - car)];
          }});
        }};
        const above = await place([470, 300], [470, 360]);
        const under = await place([470, 360], [470, 300]);
        await place([5, 300], [935, 300]);
        const edges = [$("#tag-0").getBoundingClientRect().left - stage.left, stage.right - $("#tag-1").getBoundingClientRect().right];
        return {{ canvas: [canvas.width - stage.width, canvas.height - stage.height], outline: play.getComputedStyle(play.document.querySelector("canvas")).outlineStyle, ratio: stage.width / stage.height, above, under, edges }};
        """
    )
    assert seen["canvas"] == pytest.approx([0, 0], abs=1) and seen["outline"] == "none"
    assert seen["ratio"] == pytest.approx(940 / 800, abs=0.005)
    assert seen["above"] == [[0, -14], [0, 14]]  # la evolución arriba y PPO abajo
    assert seen["under"] == [[0, 14], [0, -14]]  # y al revés si se cruzan
    assert min(seen["edges"]) >= 0  # cerca del borde no se salen


def test_the_buttons_talk_to_the_race(ask):
    seen = ask(
        """
        const { $, race, asked } = await open({});
        $("#pause").click();
        $("#sensors").click();
        const said = asked();
        await race({ paused: true, sensors: true });
        return { said, pause: $("#pause").textContent, sensors: $("#sensors").getAttribute("aria-pressed") };
        """
    )
    assert seen == {"said": "pause sensors", "pause": "Seguir", "sensors": "true"}


def test_picking_a_race_starts_it_and_picking_it_again_restarts_it(ask):
    seen = ask(
        """
        const { $, $$, asked } = await open({});
        const said = [];
        for (const pick of ["costanera", "usual", "costanera"]) {
          $(`[data-pick=${pick}]`).click();
          said.push(asked());
        }
        return [...said, $$('[aria-pressed="true"][data-pick]').length, $("#room").dataset.track];
        """
    )
    assert seen == ["costanera", "usual", "costanera", 2, "costanera"]


def test_who_asked_for_less_motion_decides_when_it_starts(ask):
    seen = ask(
        """
        const quiet = await open({ calm: true });
        const said = [quiet.asked()];
        const moving = await open({ calm: false });
        said.push(moving.asked());
        const chosen = await open({ calm: true, racing: false });
        chosen.$("[data-pick=faster]").click(); // eligió una: esa sí larga
        await chosen.race();
        return [...said, chosen.asked()];
        """
    )
    assert seen == ["pause", "", "faster"]


def test_the_race_never_takes_the_keyboard_away(ask):
    # pygbag se lleva el foco al arrancar: quien estaba en un botón lo perdía, y Tab empezaba de nuevo.
    seen = ask(
        """
        const { page, $, play, race } = await open({ racing: false });
        $("[data-pick=costanera]").focus();
        await pause(60);
        play.document.querySelector("canvas").focus();
        await race();
        return page.document.activeElement.dataset.pick;
        """
    )
    assert seen == "costanera"


# --- El gesto: la vuelta desenrollada ----------------------------------------------------------------
def test_the_line_grows_along_the_lap_and_starts_again_with_the_next(ask):
    seen = ask(
        """
        const { $, race, ink } = await open({ racing: false });
        const at = async (lap, part, expects, state = {}) => {
          await race({ spot: [lap, part], expects, ...state });
          return [ink(ORANGE), $("#value").textContent];
        };
        await at(0, 0.2, 69);
        const lap = await at(0, 0.5, 69.4);
        const next = await at(1, 0.02, 69);
        await at(1, 0.3, 40);
        const label = $("#value").getBoundingClientRect();
        const chart = $("#chart").getBoundingClientRect();
        const again = await at(0, 0.02, 50, { race: 2 });
        return { lap, next, again, label: (label.left + label.width / 2 - chart.left) / chart.width };
        """
    )
    line, says = seen["lap"]
    # Arranca donde se la empezó a ver, y termina en el punto de ahora.
    assert says == "69" and line["left"] == pytest.approx(0.2, abs=0.01)
    assert seen["label"] == pytest.approx(0.3, abs=0.01)
    for name, coins in (("next", "69"), ("again", "50")):
        line, says = seen[name]
        assert says == coins and line["left"] < 0.02  # nada de lo anterior
        # Los autos van en su carril, en cualquier punto de la vuelta: solo cuenta la línea.
    assert seen["next"][0]["top"] < seen["again"][0]["top"]  # menos monedas, más abajo


def test_the_two_cars_go_along_the_lap_below_the_line(ask):
    seen = ask(
        """
        const { race, ink } = await open({});
        const [evolution, ppo] = RACING.cars;
        await race({ cars: [{ ...evolution, laps: 2.75 }, { ...ppo, laps: 2.25 }], spot: [2, 0.25] });
        return ink(BLUE);
        """
    )
    assert (seen["left"] + seen["right"]) / 2 == pytest.approx(0.75, abs=0.005)
    assert seen["top"] > 0.8


def test_a_crash_leaves_its_mark_where_the_line_ended(ask):
    seen = ask(
        """
        const { race, ink } = await open({});
        const none = ink(INK).count;
        const [evolution, ppo] = RACING.cars;
        await race({ cars: [evolution, { ...ppo, out: "crash", seconds: 15.2 }], spot: [1, 0.66], expects: 26 });
        return [none, ink(INK)];
        """
    )
    none, mark = seen
    assert none == 0 and mark["count"] > 40
    assert (mark["left"] + mark["right"]) / 2 == pytest.approx(0.66, abs=0.005)
    assert 0.6 < mark["top"] < mark["bottom"] < 0.95


def test_what_falls_below_the_paper_leaves_through_the_bottom(ask):
    # Antes de chocar en la Costanera espera 31 monedas menos que cero: no se apoya en un piso inventado.
    seen = ask(
        """
        const { $, race, ink } = await open({ racing: false });
        const [evolution, ppo] = RACING.cars;
        await race({ race: 2, spot: [1, 0.2], expects: 69 });
        await race({ race: 2, spot: [1, 0.21], expects: -31.1 });
        await race({ race: 2, spot: [1, 0.4], expects: -31.1, cars: [evolution, { ...ppo, out: "crash" }] });
        return [ink(ORANGE), $("#value").textContent, ink(INK).bottom];
        """
    )
    line, says, mark = seen
    assert says == "−31" and mark > 0.9
    # En el papel queda solo la bajada; el otro naranja es el auto, en su carril.
    assert line["top"] < 0.15 and line["count"] < 1500


@pytest.mark.parametrize("width", [1440, 390])
def test_pointing_at_the_lap_shows_where_on_the_track(ask, width):
    notes = json.loads((WEB / "page" / "laps.json").read_text(encoding="utf-8"))
    seen = ask(
        f"""
        const {{ page, $, ink }} = await open({{ width: {width} }});
        const chart = $("#chart").getBoundingClientRect();
        const stage = $("#stage").getBoundingClientRect();
        const move = (kind, part) => $("#chart").dispatchEvent(new page.PointerEvent(kind, {{ clientX: chart.left + part * chart.width, clientY: chart.top + 20 }}));
        const ring = () => {{ const box = $("#here").getBoundingClientRect(); return [box.left + box.width / 2 - stage.left, box.top + box.height / 2 - stage.top].map((v) => (v / stage.width) * 940); }};
        const seen = {{ before: $("#here").hidden }};
        move("pointermove", 0.5);
        seen.middle = [ring(), ink(INK).count > 50];
        move("pointerdown", 1.2);
        seen.end = ring();
        move("pointerleave", 0.5);
        seen.after = [$("#here").hidden, ink(INK).count];
        return seen;
        """
    )
    path = notes["parque"]["path"]
    place, hairline = seen["middle"]
    assert place == pytest.approx(path[len(path) // 2], abs=3) and hairline
    assert seen["end"] == pytest.approx(path[-1], abs=3)  # afuera de la tira vale la punta
    assert seen["before"] and seen["after"] == [True, 0]


def test_the_keyboard_points_at_the_lap_too(ask):
    notes = json.loads((WEB / "page" / "laps.json").read_text(encoding="utf-8"))
    seen = ask(
        """
        const { page, $ } = await open({ lang: "en" });
        const chart = $("#chart");
        const press = (key) => chart.dispatchEvent(new page.KeyboardEvent("keydown", { key, cancelable: true }));
        chart.focus();
        const scrolls = press("ArrowRight"); // false: la flecha no baja la página
        for (const key of ["PageUp", "PageUp", "ArrowLeft"]) press(key);
        const seen = [scrolls, chart.ariaValueNow, chart.ariaValueText, $("#here").hidden];
        chart.blur();
        return [...seen, $("#here").hidden];
        """
    )
    usual = notes["parque"]["usual"]
    coins = round(usual[int(0.2 * len(usual))])
    assert seen == [False, "20", f"20% of the lap, {coins} coins on lap 1", False, True]


def test_without_the_noted_lap_only_the_live_line_is_drawn(ask):
    seen = ask(
        """
        const { page, $, ink } = await open({ notes: false });
        $("#chart").dispatchEvent(new page.PointerEvent("pointermove", { clientX: 900, clientY: 700 }));
        const says = $("#chart").textContent + $("#key-usual").checkVisibility();
        return { grey: ink(GREY).count, orange: ink(ORANGE).count > 20, ring: $("#here").hidden, says };
        """
    )
    says = seen.pop("says")
    assert seen == {"grey": 0, "orange": True, "ring": True}
    assert "curvas" not in says and says.endswith("false")  # ni promete lo que no está


# --- La sala, en cada pantalla ------------------------------------------------------------------------
SIZES = [
    (320, 640),
    (390, 664),
    (390, 844),
    (768, 1024),
    (1024, 700),
    (1366, 650),
    (1920, 1000),
    (2560, 1440),
]
# Lo más ancho que se llega a escribir: el resultado, con las cinco vueltas y los dos choques.
LONGEST = """
    const [evolution, ppo] = RACING.cars;
    await race({ over: true, winner: 0, interval: null, cars: [evolution, ppo].map((car) => ({ ...car, laps: 4.44, times: [10.48, 10.12, 10.13, 10.14, 10.15], out: "stall", seconds: 44.4 })) });
"""


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_screen_fits(ask, lang):
    seen = ask(
        f"""
        const seen = [];
        for (const [width, height] of {json.dumps(SIZES)}) for (const framed of [true, false]) {{
          const {{ page, $, $$, race }} = await open({{ width, height, lang: "{lang}", framed }});
          {LONGEST}
          const root = page.document.documentElement;
          const box = (one) => one.getBoundingClientRect();
          const shown = $$("body *").filter((one) => one.checkVisibility());
          const out = shown.filter((one) => box(one).width && (box(one).right > width + 0.5 || box(one).left < -0.5) && !one.matches("#stage, #stage iframe, #film, .race")).map((one) => one.className || one.tagName);
          const cut = shown.filter((one) => one.matches("button, a, h1, h2, p, span, li, ol") && one.scrollWidth > one.clientWidth + 1 && one.clientWidth > 1 && page.getComputedStyle(one).display !== "inline").map((one) => one.textContent.trim());
          const small = shown.filter((one) => one.matches("button, a.button") && one.offsetHeight < 38).map((one) => one.textContent);
          // Ningún texto pisa a otro: cada uno, con los que tiene al lado.
          const pieces = [...$$(".rival > *"), ...$$(".chart .coins, .chart .place"), ...$$(".choices button, .under button"), $("#lap"), $("#clock")].filter((one) => one.textContent);
          const range = page.document.createRange();
          const ink = pieces.map((one) => (range.selectNodeContents(one), range.getBoundingClientRect()));
          const over = [];
          ink.forEach((a, i) => ink.slice(0, i).forEach((b, j) => {{
            if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 4) over.push([pieces[i].textContent, pieces[j].textContent]);
          }}));
          seen.push({{ at: [width, height, framed], extra: Math.max(0, root.scrollWidth - width), out, cut, small, over }});
        }}
        return seen;
        """
    )
    assert len(seen) == 2 * len(SIZES)
    fine = {"extra": 0, "out": [], "cut": [], "small": [], "over": []}
    for one in seen:
        assert one == {"at": one["at"], **fine}


@pytest.mark.parametrize("lang", ["en", "es"])
@pytest.mark.parametrize(
    ("width", "height", "both"),
    [
        (390, 844, ["#stage", ".choices"]),
        (1440, 900, ["#stage", "#rival-1", ".choices", "#chart"]),
        (1920, 1000, ["#stage", "#rival-1", ".choices", "#chart"]),
        (2560, 1440, ["#stage", "#rival-1", ".choices", "#chart"]),
    ],
)
def test_the_race_and_its_lap_are_seen_together(ask, width, height, both, lang):
    # Con la barra del portfolio y sin bajar la página: en una compu, la pista, los dos pilotos, qué
    # carrera es y la vuelta desenrollada. En un celular, la pista y qué carrera es.
    seen = ask(
        f"""
        const {{ $ }} = await open({{ width: {width}, height: {height}, lang: "{lang}", framed: true }});
        return {json.dumps(both)}.map((one) => $(one).getBoundingClientRect().bottom);
        """
    )
    assert max(seen) <= height, seen


@pytest.mark.parametrize("lang", ["en", "es"])
def test_the_rows_do_not_jump_while_they_race(ask, lang):
    # Los renglones miden lo mismo al largar que con todo escrito: lo de abajo no se mueve.
    seen = ask(
        f"""
        const seen = [];
        for (const width of [2560, 1440, 1366, 768, 390, 320]) {{
          const {{ $, race }} = await open({{ width, lang: "{lang}", racing: false }});
          const top = () => $("#rival-1").getBoundingClientRect().bottom - $("#rival-0").getBoundingClientRect().top;
          const heights = [top()];
          await race();
          heights.push(top());
          {LONGEST}
          heights.push(top());
          seen.push([width, ...heights]);
        }}
        return seen;
        """
    )
    for width, *heights in seen:
        assert max(heights) - min(heights) < 1, (width, heights)


@pytest.mark.parametrize("track", ["parque", "costanera"])
def test_what_is_written_on_the_plan_never_touches_the_road(ask, track):
    # Los textos van en los huecos del circuito: se miden contra la pista de verdad.
    road = road_of(track)
    boxes = ask(
        f"""
        const seen = [];
        for (const width of [1920, 1440, 1024, 390, 320]) for (const lang of ["es", "en"]) {{
          const {{ page, $, race }} = await open({{ width, lang }});
          const stage = $("#stage").getBoundingClientRect();
          const k = 940 / stage.width;
          const range = page.document.createRange();
          for (const state of [{{}}, {{ over: true, winner: 0, interval: 0.37 }}, {{ over: true, winner: 0, interval: null }}, {{ over: true, winner: 0, interval: null, cars: RACING.cars.map((car) => ({{ ...car, out: "crash" }})) }}]) {{
            await race({{ track: "{track}", race: Math.random(), ...state }});
            for (const one of ["#lap", "#clock"]) {{
              range.selectNodeContents($(one));
              for (const box of range.getClientRects()) seen.push([$(one).textContent, width, [(box.left - stage.left) * k, (box.top - stage.top) * k, (box.right - stage.left) * k, (box.bottom - stage.top) * k]]);
            }}
          }}
        }}
        return seen;
        """
    )
    assert len(boxes) >= 5 * 2 * 4 * 2
    for text, width, (left, top, right, bottom) in boxes:
        spots = road[max(0, int(top)) : int(bottom), max(0, int(left)) : int(right)]
        assert not spots.any(), (text, width)


CONTRAST = """
    const paint = Object.assign(page.document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
    // El color que llega a la pantalla: `color` pintado arriba de `back`.
    const over = (color, back, opacity = 1) => {
      for (const [one, alpha] of [[back, 1], [color, opacity]]) {
        paint.globalAlpha = alpha;
        paint.fillStyle = one;
        paint.fillRect(0, 0, 1, 1);
      }
      const [r, g, b] = paint.getImageData(0, 0, 1, 1).data;
      return `rgb(${r} ${g} ${b})`;
    };
    const light = (color) => color.match(/[\\d.]+/g).map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const behind = (node) => !node ? "rgb(255 255 255)" : over(page.getComputedStyle(node).backgroundColor, behind(node.parentElement));
    const ratio = (front, back) => { const [a, b] = [light(front), light(back)]; return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); };
"""


def test_every_text_can_be_read(ask):
    # Contraste de cada texto con el fondo que tiene atrás: 4,5 como mínimo (nivel AA).
    seen = ask(
        f"""
        const {{ page, $ }} = await open({{}});
        {CONTRAST}
        const seen = [];
        const walker = page.document.createTreeWalker(page.document.body, 4);
        for (let text; (text = walker.nextNode()); ) {{
          const node = text.parentElement;
          if (!text.data.trim() || !node.checkVisibility() || node.closest("script")) continue;
          const look = page.getComputedStyle(node);
          const back = behind(node);
          seen.push([ratio(over(look.color, back, Number(look.opacity)), back), text.data.trim().slice(0, 40)]);
        }}
        return seen;
        """
    )
    assert len(seen) > 40
    assert {"Vuelta 2", "9,60 s", "70 monedas", "va primero", "69"} <= {text for _, text in seen}
    assert [one for one in seen if one[0] < 4.5] == []


def test_the_keyboard_focus_can_be_seen(ask):
    seen = ask(
        f"""
        const {{ page, $, $$ }} = await open({{}});
        {CONTRAST}
        return $$("button, a, #chart").filter((one) => one.checkVisibility()).map((one) => {{
          one.focus({{ focusVisible: true, preventScroll: true }});
          const look = page.getComputedStyle(one);
          const back = behind(one.parentElement);
          return [look.outlineStyle === "none" ? 0 : ratio(over(look.outlineColor, back), back), one.id || one.textContent];
        }});
        """
    )
    assert len(seen) >= 12
    assert [one for one in seen if one[0] < 3] == []


def test_with_the_frame_nothing_is_said_twice(ask):
    seen = ask(
        """
        const looks = {};
        for (const framed of [true, false]) {
          const { page, $ } = await open({ framed });
          looks[framed] = { bar: $(".masthead").checkVisibility(), letter: page.getComputedStyle(page.document.body).fontFamily.split(",")[0] };
        }
        return looks;
        """
    )
    # Sola, la página dice de quién es, cambia el idioma y trae su letra. Con la barra, usa la de ella.
    assert seen["false"] == {"bar": True, "letter": "Archivo"}
    assert seen["true"] == {"bar": False, "letter": '"Archivo Frame"'}


def test_the_page_changes_language_without_losing_the_race(ask):
    seen = ask(
        """
        const { page, $, play } = await open({ lang: "en" });
        const say = () => [page.document.documentElement.lang, $("h1").textContent, $("#lap").textContent, $("#clock").textContent,
          $("#pause").textContent, $("#rival-0 .laps").textContent, $("#rival-0 li").textContent, $("#rival-1 .gap").textContent, $(".chart .coins").textContent, $(".choices").ariaLabel, $("#more").href];
        const english = say();
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "es" }));
        const spanish = say();
        $("#lang").click();
        return { english, spanish, back: say(), same: $("#demo").contentWindow === play && play.demoReady };
        """
    )
    home = "https://lucas-arce6.github.io/"
    english = ["en", "Evolution races reinforcement learning", "Lap 2", "0:15.2 of 0:45", "Pause"]
    spanish = ["es", "Evolución contra aprendizaje por premios", "Vuelta 2", "0:15,2 de 0:45"]
    assert seen["english"] == [
        *english,
        *["1.68 laps", "9.48 s", "0.15 s behind", "70 coins", "Pick a race", home],
    ]
    assert seen["spanish"] == [
        *[*spanish, "Pausa", "1,68 vueltas", "9,48 s", "a 0,15 s", "70 monedas"],
        *["Elegí la carrera", f"{home}es/"],
    ]
    assert seen["back"] == seen["english"] and seen["same"]


# --- Lo que se ve leyendo los archivos -----------------------------------------------------------------
PAGE = (WEB / "page" / "index.html").read_text(encoding="utf-8")
CSS = (WEB / "page" / "page.css").read_text(encoding="utf-8")


def test_every_text_has_its_spanish_version():
    # Cada texto suelto del cuerpo tiene al lado su data-es, salvo los nombres propios.
    body = re.sub(
        r"<!--.*?-->|<script.*?</script>", "", PAGE.partition("<body")[2], flags=re.DOTALL
    )
    texts = re.findall(r"<(\w+)([^>]*)>([^<>]*[A-Za-z][^<>]*)<", body)
    alone = [text for _, attributes, text in texts if "data-es=" not in attributes]
    assert alone == [
        "rl-vs-evolution-cars",
        "Lucas Arce",
        "LinkedIn",
        "En español",
        "PPO",
        "Pause",
        "PPO",
    ]


def test_the_browser_paints_its_edges_like_the_room():
    room = re.search(r"--room: (#\w{6});", CSS).group(1)
    assert f'<meta name="theme-color" content="{room}">' in PAGE


def test_the_page_says_who_made_it_and_where_the_code_is():
    assert '<html lang="en">' in PAGE and "Lucas Arce" in PAGE
    assert "https://github.com/Lucas-Arce6/rl-vs-evolution-cars" in PAGE
    assert "https://www.linkedin.com/in/arce-lucas" in PAGE
    for tag in ("og:title", "og:description", "og:image", "og:url"):
        assert f'property="{tag}"' in PAGE


def test_online_the_page_wears_the_frame_of_the_portfolio():
    # La barra se pone antes que todo lo demás, con el nombre del repo.
    body = PAGE.partition("<body")[2].partition(">")[2].lstrip()
    assert body.startswith('<script src="/frame.js" data-project="rl-vs-evolution-cars"></script>')


def test_the_letters_travel_with_the_page(tmp_path):
    # Nada se le pide a otro sitio, y cada letra va con su licencia al lado.
    play = tmp_path / "play"
    play.mkdir()
    (play / "index.html").write_text(PLAY)
    build.assemble(play, tmp_path / "site")
    fonts = re.findall(r'url\("([^"]+)"\)', CSS)
    assert len(fonts) == 2
    for font, name in zip(fonts, ["Barlow", "Archivo"], strict=True):
        path = tmp_path / "site" / font
        assert path.is_file() and path.stat().st_size < 120_000
        assert (path.parent / f"{name}-OFL.txt").is_file()

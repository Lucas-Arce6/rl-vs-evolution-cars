// La página que rodea la carrera: el idioma, la espera, los botones, lo escrito en la pista, el renglón de
// cada piloto y la vuelta desenrollada. La carrera (Python) corre adentro del iframe y solo dibuja la
// pista; se hablan por variables de su ventana (la clase Page de web/main.py). Publicada, arriba lleva la
// barra del portfolio (frame.js), que cambia el idioma y pone la grabación mientras Python carga.
"use strict";

const LANG_KEY = "demo-lang";
const GIVE_UP_MS = 60000; // si en un minuto no arrancó, se dice y se ofrece el README
const SCREEN = { width: 940, height: 800 }; // la pista que dibuja Python (autos/config.py)
const TAG_SWAP = 20; // con la evolución más de 20 puntos por debajo de PPO, los cartelitos cambian de lado
// La altura de la tira, en monedas: con el auto de siempre va de 65 a 70. Lo que cae más abajo se sale del
// papel, y el número dice hasta dónde.
const COINS = { low: 20, high: 76, marks: [70, 50, 30] };
const LANE = 16; // abajo de la línea, el carril donde van los dos autos
const COLORS = { evolution: "#257de0", ppo: "#d9692a", usual: "#6b747a", rule: "#cfd5d9", corner: "#dfe3e6", ink: "#1f2428" };

const WORDS = {
  en: {
    lap: (n) => `Lap ${n}`,
    clock: (now) => `${now} of 0:45`,
    won: ["Evolution wins", "PPO wins"],
    tie: "A tie",
    by: (seconds) => `by ${seconds} seconds`,
    bothOut: "It crashed further on",
    further: "It got further",
    laps: (n) => `${n === "1.00" ? "lap" : "laps"}`,
    leads: "in the lead",
    even: "level",
    behind: (seconds) => `${seconds} s behind`,
    wonBy: (seconds) => `won by ${seconds} s`,
    crash: (at) => `crashed at ${at} s`,
    stall: (at) => `out at ${at} s`,
    coins: (n) => `${n} coins`,
    start: "start",
    finish: "one lap",
    corners: "The grey bands are corners",
    at: (part, coins) => `${part}% of the lap, ${coins} coins on lap 1`,
    pause: "Pause",
    go: "Go on",
    failed: "The demo didn't start in this browser. ",
    recording: "Watch the recording on GitHub",
    other: "En español",
  },
  es: {
    lap: (n) => `Vuelta ${n}`,
    clock: (now) => `${now} de 0:45`,
    won: ["Ganó la evolución", "Ganó PPO"],
    tie: "Empate",
    by: (seconds) => `por ${seconds} segundos`,
    bothOut: "Chocó más lejos",
    further: "Llegó más lejos",
    laps: (n) => `${n === "1.00" ? "vuelta" : "vueltas"}`,
    leads: "va primero",
    even: "parejos",
    behind: (seconds) => `a ${seconds} s`,
    wonBy: (seconds) => `ganó por ${seconds} s`,
    crash: (at) => `chocó a los ${at} s`,
    stall: (at) => `afuera a los ${at} s`,
    coins: (n) => `${n} monedas`,
    start: "largada",
    finish: "una vuelta",
    corners: "Las franjas grises son curvas",
    at: (part, coins) => `${part} % de la vuelta, ${coins} monedas en la vuelta 1`,
    pause: "Pausa",
    go: "Seguir",
    failed: "La demo no arrancó en este navegador. ",
    recording: "Mirá la grabación en GitHub",
    other: "In English",
  },
};

const $ = (id) => document.getElementById(id);
const frame = $("demo");
const chart = $("chart");
const line = $("line");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const picks = [...document.querySelectorAll("[data-pick]")];

let lang = "en";
let words = WORDS.en;
let startedAt = 0;
let waiting = null; // la espera de frame.js, si está
let gaveUp = false;
let inside = null; // la ventana de la carrera, cuando ya dibujó

let notes = null; // laps.json: de cada pista, por dónde va, sus curvas y la primera vuelta anotada
let state = null; // lo último que contó la carrera
let asked = {}; // lo que se eligió y todavía no largó: { track, car }
let trace = []; // la vuelta de ahora de PPO: [dónde, cuántas monedas espera]
let pointed = null; // qué parte de la vuelta se está señalando, de 0 a 1
let focused = null; // dónde estaba el teclado antes de que la carrera se lo lleve
const seen = {}; // el último texto de cada variable: si no cambió, no hay nada que hacer

// La carrera elegida, o la que corre.
const track = () => asked.track ?? state?.track ?? "parque";
const car = () => asked.car ?? (state?.faster ? "faster" : "usual");

// --- El idioma ---------------------------------------------------------------------------------------
function pickLanguage() {
  const wanted = new URLSearchParams(location.search).get("lang");
  let saved = null;
  try {
    saved = localStorage.getItem(LANG_KEY);
  } catch {
    // sin localStorage (modo privado estricto): se elige por el navegador
  }
  const choice = wanted || saved || navigator.language || "";
  return choice.toLowerCase().startsWith("es") ? "es" : "en";
}

// Cada texto en castellano vive al lado del inglés, en data-es (o data-es-aria). La primera vez se anota
// la versión en inglés al lado (data-en...), para poder volver.
const TEXTS = [["es", "textContent"], ["esAria", "ariaLabel"]];
function setLanguage(next) {
  lang = next;
  words = WORDS[next];
  document.documentElement.lang = next;
  for (const el of document.querySelectorAll("[data-es], [data-es-aria]")) {
    for (const [es, property] of TEXTS) {
      if (!(es in el.dataset)) continue;
      const en = es.replace("es", "en");
      el.dataset[en] ??= el[property];
      el[property] = el.dataset[next === "es" ? es : en];
    }
  }
  $("lang").textContent = words.other;
  $("lang").lang = next === "es" ? "en" : "es";
  $("more").href = next === "es" ? "https://lucas-arce6.github.io/es/" : "https://lucas-arce6.github.io/";
  if (gaveUp) offerRecording();
  layOutChart();
  showState();
}

function chooseLanguage(next) {
  try {
    localStorage.setItem(LANG_KEY, next);
  } catch {
    // sin localStorage: el idioma dura hasta recargar
  }
  setLanguage(next);
}

const say = (number, digits) => {
  const text = number.toFixed(digits);
  return lang === "es" ? text.replace(".", ",") : text;
};

// --- La carrera: arrancarla, escucharla y pedirle cosas ------------------------------------------------
function start() {
  startedAt = performance.now();
  waiting = window.demoFrame?.wait($("film"), "python") ?? null;
  $("loading").hidden = Boolean(waiting); // la espera de frame.js ya lo dice
  document.body.classList.toggle("waiting", Boolean(waiting));
  frame.src = document.body.dataset.play;
}

function findRace() {
  try {
    return frame.contentWindow?.demoReady ? frame.contentWindow : null;
  } catch {
    return null;
  }
}

function ask(what) {
  if (inside) inside.demoActions = `${inside.demoActions || ""} ${what}`;
}

// La carrera ya dibujó: se saca la espera, y su dibujo ocupa todo el iframe (pygbag lo mide por su cuenta
// una sola vez, y si la página todavía se estaba acomodando queda más chico), sin el contorno que le pone
// el navegador.
function arrived() {
  inside.document.head.insertAdjacentHTML(
    "beforeend",
    "<style>canvas { position: fixed !important; inset: 0 !important; width: 100% !important; height: 100% !important; outline: 0 !important }</style>",
  );
  waiting?.done();
  waiting = null;
  document.body.classList.remove("waiting");
  gaveUp = false;
  $("loading").hidden = true;
  $("painted").hidden = false;
  for (const button of document.querySelectorAll("[data-action]")) button.disabled = false;
  const chosen = Object.values(asked);
  if (chosen.length) ask(chosen.join(" "));
  else if (calm.matches) ask("pause"); // quien pidió menos movimiento decide cuándo arranca
}

function offerRecording() {
  const link = document.createElement("a");
  link.href = $("code").href;
  link.textContent = words.recording;
  $("loading").replaceChildren(words.failed, link);
}

function giveUp() {
  gaveUp = true;
  waiting?.fail();
  offerRecording();
  $("loading").hidden = Boolean(waiting);
}

// Lo que cambió desde el cuadro anterior en una variable de la carrera, o null.
function news(name) {
  const text = inside[name];
  if (!text || text === seen[name]) return null;
  seen[name] = text;
  return JSON.parse(text);
}

// pygbag se lleva el foco del teclado al arrancar. Quien estaba en un botón lo recupera ahí mismo.
function keepFocus() {
  if (document.activeElement !== frame) return void (focused = document.activeElement);
  frame.blur();
  focused?.focus({ preventScroll: true });
}

function everyFrame() {
  keepFocus();
  if (!inside && (inside = findRace())) arrived();
  if (inside) {
    inside.onbeforeunload = null; // pygbag pregunta "¿seguro que te vas?" al salir: acá no hay nada que perder
    const now = news("demoState");
    if (now) follow(now);
  } else if (!gaveUp && performance.now() - startedAt > GIVE_UP_MS) {
    giveUp();
  }
  requestAnimationFrame(everyFrame);
}

function follow(now) {
  const before = state;
  state = now;
  if (asked.track === now.track) delete asked.track;
  if (asked.car === (now.faster ? "faster" : "usual")) delete asked.car;
  // Otra carrera, o la vuelta siguiente: la línea empieza de nuevo.
  if (before?.race !== now.race || before.spot[0] !== now.spot[0]) trace = [];
  const last = trace.at(-1);
  if (!last || now.spot[1] > last[0]) trace.push([now.spot[1], now.expects]);
  else if (now.spot[1] === last[0]) last[1] = now.expects;
  if (before?.race !== now.race) showChoice();
  showState();
  drawLine();
}

// --- Elegir la carrera -----------------------------------------------------------------------------------
function showChoice() {
  $("room").dataset.track = track();
  for (const button of picks) {
    button.setAttribute("aria-pressed", String([track(), car()].includes(button.dataset.pick)));
  }
  point(null);
  drawLine();
}

for (const button of picks) {
  // Apretar la que ya corre la hace largar de nuevo.
  button.addEventListener("click", () => {
    const { pick } = button.dataset;
    asked = { ...asked, [pick === "usual" || pick === "faster" ? "car" : "track"]: pick };
    ask(pick);
    showChoice();
  });
}

// --- Lo escrito en la pista y el renglón de cada piloto ----------------------------------------------------
const setText = (el, text) => {
  if (el.textContent !== text) el.textContent = text;
};

function clockText(time) {
  const tenths = Math.round(time * 10);
  const text = `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, "0")}.${tenths % 10}`;
  return lang === "es" ? text.replace(".", ",") : text;
}

function showState() {
  for (const i of [0, 1]) showRival(i);
  setText($("pause"), state?.paused ? words.go : words.pause);
  if (!state) return;
  const { cars, over, winner, interval } = state;
  if (over) {
    setText($("lap"), winner === null ? words.tie : words.won[winner]);
    const how = interval !== null ? words.by(say(interval, 2)) : cars.every(({ out }) => out) ? words.bothOut : words.further;
    setText($("clock"), winner === null ? "" : how);
  } else {
    setText($("lap"), words.lap(Math.floor(Math.max(...cars.map(({ laps }) => laps))) + 1));
    setText($("clock"), words.clock(clockText(state.time)));
  }
  // El resultado, y solo el resultado, para quien escucha la página: el reloj sería un parloteo.
  setText($("result"), over ? `${$("lap").textContent}. ${$("clock").textContent}` : "");
  const swapped = cars[0].at[1] - cars[1].at[1] > TAG_SWAP;
  cars.forEach(({ at: [x, y] }, i) => {
    const tag = $(`tag-${i}`);
    tag.hidden = false;
    tag.classList.toggle("below", (i === 1) !== swapped);
    tag.style.left = `clamp(46px, ${(x / SCREEN.width) * 100}%, 100% - 46px)`; // que no se salga
    tag.style.top = `${(y / SCREEN.height) * 100}%`;
  });
  $("sensors").setAttribute("aria-pressed", String(state.sensors));
}

function gapOf(i) {
  if (!state) return "";
  const { cars, over, winner, first, interval } = state;
  const { out, seconds } = cars[i];
  if (out) return words[out](say(seconds, 1));
  if (over) return interval === null ? "" : i === winner ? words.wonBy(say(interval, 2)) : words.behind(say(interval, 2));
  if (first === null) return words.even;
  if (first === i) return words.leads;
  return interval === null ? "" : words.behind(say(interval, 2));
}

function showRival(i) {
  const row = $(`rival-${i}`);
  const laps = (state?.cars[i].laps ?? 0).toFixed(2);
  const says = row.querySelector(".laps");
  if (!says.firstChild) says.append(document.createElement("b"), "");
  setText(says.firstChild, lang === "es" ? laps.replace(".", ",") : laps);
  says.lastChild.data = ` ${words.laps(laps)}`;
  setText(row.querySelector(".gap"), gapOf(i));
  const mine = state?.cars[i].times ?? [];
  const other = state?.cars[1 - i].times ?? [];
  const list = row.querySelector(".times");
  while (list.children.length > mine.length) list.lastChild.remove();
  mine.forEach((seconds, k) => {
    const item = list.children[k] ?? list.appendChild(document.createElement("li"));
    setText(item, `${say(seconds, 2)} s`);
    item.className = k in other && seconds < other[k] ? "best" : "";
  });
}

// --- La vuelta desenrollada ----------------------------------------------------------------------------------
const heightOf = (coins, height) => 1 + ((COINS.high - coins) / (COINS.high - COINS.low)) * (height - LANE - 2);

function layOutChart() {
  for (const old of chart.querySelectorAll(".coins, .place")) old.remove();
  const label = (className, text, style) => {
    const el = Object.assign(document.createElement("span"), { className, textContent: text, ariaHidden: "true" });
    Object.assign(el.style, style);
    chart.append(el);
  };
  const height = chart.clientHeight;
  const narrow = chart.clientWidth < 420; // en un celular, el número solo
  COINS.marks.forEach((coins, i) => {
    label("coins", i || narrow ? String(coins) : words.coins(coins), { top: `${heightOf(coins, height)}px` });
  });
  label("place", words.start, { left: "0" });
  $("key-usual").hidden = !notes;
  if (notes && !narrow) label("place", words.corners, { left: "50%", translate: "-50% 0" });
  label("place", words.finish, { right: "0" });
  drawLine();
}

function drawLine() {
  const [width, height] = [chart.clientWidth, chart.clientHeight];
  if (!width) return;
  const k = Math.min(devicePixelRatio || 1, 2);
  if (line.width !== Math.round(width * k) || line.height !== Math.round(height * k)) {
    line.width = Math.round(width * k);
    line.height = Math.round(height * k);
  }
  const pen = line.getContext("2d");
  pen.setTransform(k, 0, 0, k, 0, 0);
  pen.clearRect(0, 0, width, height);
  const lap = notes?.[track()];
  const floor = height - LANE / 2;
  pen.fillStyle = COLORS.corner;
  for (const [from, to] of lap?.corners ?? []) pen.fillRect(from * width, 0, (to - from) * width, height);
  pen.fillStyle = COLORS.rule;
  for (const coins of COINS.marks) pen.fillRect(0, Math.round(heightOf(coins, height)), width, 1);
  pen.fillRect(0, Math.round(floor), width, 1);

  const stroke = (points, color, thick) => {
    pen.save();
    pen.beginPath();
    pen.rect(0, 0, width, floor); // hasta el carril de los autos
    pen.clip();
    pen.beginPath();
    for (const [x, coins] of points) pen.lineTo(x * width, heightOf(coins, height));
    Object.assign(pen, { strokeStyle: color, lineWidth: thick, lineJoin: "round", lineCap: "round" });
    pen.stroke();
    pen.restore();
  };
  if (lap) stroke(lap.usual.map((coins, i) => [i / lap.usual.length, coins]), COLORS.usual, 1.75);

  // Lo que corre ahora, salvo que se haya elegido otra y todavía no largó.
  const racing = state && state.track === track() && state.faster === (car() === "faster");
  $("value").hidden = !racing;
  if (racing) {
    stroke(trace, COLORS.ppo, 3.5);
    const [x, coins] = trace.at(-1);
    const [left, top] = [x * width, Math.min(heightOf(coins, height), floor)];
    pen.lineWidth = 2;
    // Los dos autos, en el carril de abajo: cuánto se sacan, a lo largo de la vuelta.
    [COLORS.evolution, COLORS.ppo].forEach((color, i) => {
      pen.beginPath();
      pen.arc(Math.min(Math.max((state.cars[i].laps % 1) * width, 6), width - 6), floor, 5, 0, Math.PI * 2);
      Object.assign(pen, { fillStyle: color, strokeStyle: "#fff" });
      pen.fill();
      pen.stroke();
    });
    if (state.cars[1].out) {
      pen.beginPath();
      for (const s of [-1, 1]) {
        pen.moveTo(left - 6 * s, top - 6);
        pen.lineTo(left + 6 * s, top + 6);
      }
      Object.assign(pen, { strokeStyle: COLORS.ink, lineWidth: 3.5 });
      pen.stroke();
    } else {
      pen.beginPath();
      pen.arc(left, top, 5, 0, Math.PI * 2);
      pen.fillStyle = COLORS.ppo;
      pen.fill();
    }
    setText($("value"), String(Math.round(coins)).replace("-", "−"));
    Object.assign($("value").style, { left: `clamp(16px, ${left}px, 100% - 16px)`, top: `${top}px` });
  }
  if (pointed !== null) {
    pen.fillStyle = COLORS.ink;
    pen.fillRect(Math.round(pointed * width) - 0.5, 0, 1.5, height);
  }
}

// Señalar un punto de la tira marca ese lugar en la pista. Con el teclado, las flechas lo corren.
function point(part) {
  pointed = notes && part !== null ? Math.min(Math.max(part, 0), 0.9999) : null;
  $("here").hidden = pointed === null;
  chart.ariaValueNow = String(Math.round((pointed ?? 0) * 100));
  chart.ariaValueText = "";
  if (pointed === null) return;
  const { path, usual } = notes[track()];
  const [x, y] = path[Math.floor(pointed * path.length)];
  chart.ariaValueText = words.at(chart.ariaValueNow, Math.round(usual[Math.floor(pointed * usual.length)]));
  Object.assign($("here").style, { left: `${(x / SCREEN.width) * 100}%`, top: `${(y / SCREEN.height) * 100}%` });
}
for (const name of ["pointermove", "pointerdown"]) {
  chart.addEventListener(name, (event) => {
    const { left, width } = chart.getBoundingClientRect();
    point((event.clientX - left) / width);
    drawLine();
  });
}
const STEPS = { ArrowRight: 0.01, ArrowUp: 0.01, ArrowLeft: -0.01, ArrowDown: -0.01, PageUp: 0.1, PageDown: -0.1, Home: -1, End: 1 };
chart.addEventListener("keydown", (event) => {
  if (!(event.key in STEPS)) return;
  event.preventDefault();
  point((pointed ?? 0) + STEPS[event.key]);
  drawLine();
});
for (const name of ["pointerleave", "pointercancel", "blur"]) {
  chart.addEventListener(name, () => {
    point(null);
    drawLine();
  });
}

for (const button of document.querySelectorAll("[data-action]")) {
  button.disabled = true; // hasta que haya carrera
  button.addEventListener("click", () => ask(button.dataset.action));
}
$("lang").addEventListener("click", () => chooseLanguage(lang === "es" ? "en" : "es"));
addEventListener("demo:lang", (event) => chooseLanguage(event.detail));
new ResizeObserver(layOutChart).observe(chart);

setLanguage(pickLanguage());
fetch("laps.json")
  .then((answer) => answer.json())
  .then((laps) => {
    notes = laps;
    layOutChart();
  })
  .catch(() => {}); // sin la vuelta anotada, la tira muestra solo lo que corre
start();
requestAnimationFrame(everyFrame);

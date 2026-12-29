// 1,000 dots, one per question. The number of filled dots is the measured share; which dots are filled carries no meaning.
const COLS = 40, ROWS = 25, STEP = 20;
const svg = document.getElementById("dots");
const count = document.getElementById("count");
const text = document.getElementById("countText");
const buttons = [...document.querySelectorAll(".modes button")];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Fixed shuffle, so every visit shows the same picture.
const order = Array.from({ length: COLS * ROWS }, (_, i) => i);
let seed = 1700;
for (let i = order.length - 1; i > 0; i--) {
  seed = (seed * 1103515245 + 12345) % 2147483648;
  const j = Math.floor((seed / 2147483648) * (i + 1));
  [order[i], order[j]] = [order[j], order[i]];
}
const dots = order.map((place) => {
  const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  c.setAttribute("cx", (place % COLS) * STEP + STEP / 2);
  c.setAttribute("cy", Math.floor(place / COLS) * STEP + STEP / 2);
  c.setAttribute("r", 6.6);
  return c;
});
svg.append(...dots);

let shown = 0, frame = 0;
function paint(n) {
  for (let i = Math.min(shown, n); i < Math.max(shown, n); i++) dots[i].classList.toggle("on", i < n);
  shown = n;
  count.textContent = n.toLocaleString("en-US");
}
function show(button, animate = !calm) {
  const target = Number(button.dataset.n), from = shown, start = performance.now();
  buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  text.textContent = button.dataset.text;
  svg.setAttribute("aria-label", `${target} of 1,000 dots filled: ${button.dataset.text}`);
  cancelAnimationFrame(frame);
  if (!animate) return paint(target);
  const tick = (now) => {
    const t = Math.min(1, (now - start) / 900);
    paint(Math.round(from + (target - from) * (1 - (1 - t) ** 3)));
    if (t < 1) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

let touched = false;
buttons.forEach((b) => b.addEventListener("click", () => { touched = true; show(b); }));
if (calm || document.hidden) show(buttons[1], false);
else {
  show(buttons[0], false);
  setTimeout(() => { if (!touched) show(buttons[1]); }, 1100);
}

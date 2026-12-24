const $ = id => document.getElementById(id);
const box = $("text");
let timer, controller, latest = 0;

function show(data, text) {
  const scored = data && data.score !== null;
  $("verdict").textContent = scored ? `${data.label} risk` : "Waiting for text";
  document.querySelector("aside").className = "card " + (scored ? data.label : "");
  const meter = document.querySelector(".meter");
  meter.style.setProperty("--p", scored ? data.score : 0);
  meter.setAttribute("aria-valuenow", scored ? data.score : 0);
  $("num").textContent = scored ? data.score : "–";
  $("note").textContent =
    data && !scored ? "No words the model recognizes yet." :
    scored && data.word_count < 30 ? "Very short text, so this score is unreliable. Paste the full post." : "";

  const words = scored ? data.words : [];
  $("words").replaceChildren(...words.map(w => Object.assign(document.createElement("li"), { textContent: w })));

  // Python counts code points, so split the same way (emoji stay aligned)
  const chars = Array.from(text || "");
  const spans = scored ? data.spans : [];
  const parts = [];
  let pos = 0;
  for (const [start, end] of spans) {
    parts.push(chars.slice(pos, start).join(""));
    parts.push(Object.assign(document.createElement("mark"), { textContent: chars.slice(start, end).join("") }));
    pos = end;
  }
  parts.push(chars.slice(pos).join(""));
  $("preview").replaceChildren(...parts);
  $("marked").hidden = !spans.length;
}

async function analyze(id) {
  const text = box.value;
  controller = new AbortController();
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    if (id === latest) show(data, text);
  } catch (err) {
    if (id !== latest) return;
    show(null);
    $("verdict").textContent = "Couldn’t check this post";
    $("note").textContent = "Check your connection, then edit the text to try again.";
  }
}

function schedule(delay = 500) {
  clearTimeout(timer);
  controller?.abort();       // cancel the outdated request
  const id = ++latest;       // and ignore it if it still arrives
  $("count").textContent = `${box.value.split(/\s+/).filter(Boolean).length} words`;
  show(null);                // never leave an old score beside new text
  if (!box.value.trim()) return;
  $("verdict").textContent = "Checking…";
  timer = setTimeout(() => analyze(id), delay);
}

box.addEventListener("input", () => schedule());
$("clear").addEventListener("click", () => { box.value = ""; schedule(); box.focus(); });
document.querySelectorAll("[data-example]").forEach(button =>
  button.addEventListener("click", async () => {
    try {
      const examples = await (await fetch("/examples")).json();
      box.value = examples[button.dataset.example];
      schedule(0);
    } catch {
      $("note").textContent = "Couldn’t load the example. Try again.";
    }
  }));

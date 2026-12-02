import { SerialLines, status, ask, prompts, writeCardFile } from "./protocol.mjs";
import { flashBoard, loadAssets, loadRelease } from "./release.mjs";

const el = id => document.getElementById(id);
let release, results, busy = false;
const supported = window.isSecureContext && Boolean(navigator.serial);

function controls() {
  el("install").disabled = busy || !supported || !release || !el("confirm").checked;
  el("resume").disabled = busy || !supported || !release || !el("confirm").checked;
  el("test").disabled = busy || !supported || !release;
  el("benchmark").disabled = busy || !supported || !release;
  el("save").disabled = busy || !results;
  el("confirm").disabled = busy;
}

function message(text, error = false) {
  el("status").textContent = text;
  el("status").classList.toggle("error", error);
}
function progress(value) {
  el("progress").hidden = value == null;
  if (value != null) el("progress").value = value;
}
function drawReport() {
  el("report").hidden = !results;
  if (!results) return;
  const list = el("replies");
  list.replaceChildren();
  for (const row of results.runs) {
    const li = document.createElement("li");
    li.textContent = row.prompt + " → " + row.reply + " · " + (row.ready_us / 1e6).toFixed(2) + " s to ready";
    list.append(li);
  }
  const tokens = results.runs.reduce((sum, row) => sum + row.text_tokens, 0);
  const generation = results.runs.reduce((sum, row) => sum + row.generation_us, 0);
  el("summary").textContent = results.runs.length + " completed · " + tokens + " text tokens" +
    (generation ? " · " + (tokens * 1e6 / generation).toFixed(2) + " tokens/s after prompt processing" : "");
}

async function applicationPort(port) {
  let last;
  for (let attempt = 0; attempt < 8; attempt++) {
    try {
      await port.open({ baudRate: 115200, bufferSize: 16384 });
      return new SerialLines(port);
    } catch (error) {
      last = error;
      if (attempt < 7) await new Promise(resolve => setTimeout(resolve, 600));
    }
  }
  throw new Error("Could not reopen USB. Close serial monitors, then choose Finish card setup. " + last.message);
}

async function run(mode) {
  if (busy || !release || !supported) return;
  const installing = mode === "install" || mode === "resume";
  if (installing && !el("confirm").checked) return;
  busy = true;
  results = null;
  drawReport();
  controls();
  let link;
  try {
    message("Choose the XIAO USB port.");
    // Request the port inside the button's activation, before any network or USB waits.
    const port = await navigator.serial.requestPort();
    let cardData;
    if (installing) {
      message("Checking release files…");
      cardData = await loadAssets(release.card);
      if (mode === "install") {
        const images = await loadAssets(release.flash);
        message("Checking the board and writing flash…");
        await flashBoard(port, release, images, (index, done, total) => {
          message("Writing " + release.flash[index].path.split("/").pop());
          if (total) progress(100 * done / total);
        });
        progress(null);
        message("Flash verified. Waiting for the touchscreen firmware…");
      }
    }
    link = await applicationPort(port);
    let state = await status(link);
    if (installing) {
      if (state.card_protocol !== "1" || state.build !== release.revision)
        throw new Error("This board is running a different build. Select Install PocketGPT to use this release.");
      for (const entry of release.card) {
        message("Checking microSD · " + entry.destination);
        try {
          await writeCardFile(link, entry, cardData[entry.index], n => progress(100 * n / entry.bytes));
        } catch (error) {
          throw new Error(entry.destination + " — " + error.message);
        }
      }
      progress(null);
      message("Checking the model from flash and microSD…");
      state = await status(link, "!card-boot");
    }
    if (state.state !== "ready" || state.ready !== "1") throw new Error("Model startup reported " + state.state + ".");
    results = { installer_revision: release.revision, firmware_revision: state.build || null,
                tested_at: new Date().toISOString(), board: state.v, source: "serial", runs: [] };
    const questions = mode === "benchmark" ? [...prompts, ...prompts.toReversed()] : ["hello"];
    for (const question of questions) {
      message("Waiting for the XIAO to answer “" + question + "”…");
      results.runs.push(await ask(link, question));
      drawReport();
    }
    results.completed = true;
    message(installing ? "PocketGPT is ready. Type your own question on the round display." : "Board test passed.");
  } catch (error) {
    const description = error.name === "NotFoundError" ? "No USB port selected." : error.message;
    if (results) {
      results.completed = false;
      results.error = description;
      drawReport();
    }
    message(description.includes("existing-file")
      ? description + ". Move the mismatched file off the card, then retry Finish card setup."
      : description, true);
  } finally {
    if (link) {
      try { await link.close(); } catch { /* A reset or unplug can already have closed the port. */ }
    }
    progress(null);
    busy = false;
    controls();
  }
}

el("confirm").addEventListener("change", controls);
for (const mode of ["install", "resume", "test", "benchmark"]) el(mode).addEventListener("click", () => run(mode));
el("save").addEventListener("click", () => {
  if (!results) return;
  const blob = new Blob([JSON.stringify(results, null, 2) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "pocketgpt-board-report.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
try {
  release = await loadRelease();
  el("revision").textContent = "Release " + release.revision.slice(0, 12);
  message(supported ? "Ready to connect." : "Open this page in a desktop browser with Web Serial to connect a board.");
} catch (error) { message(error.message, true); }
controls();

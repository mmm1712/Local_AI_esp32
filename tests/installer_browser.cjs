// Runs against a packaged release in real Chromium. USB and flash are emulated.
const assert = require("node:assert/strict");
const { createServer } = require("node:http");
const { readFile } = require("node:fs/promises");
const path = require("node:path");

async function check(site) {
  const { chromium } = require("playwright");
  const release = JSON.parse(await readFile(path.join(site, "release.json")));
  const types = { ".html": "text/html", ".mjs": "text/javascript", ".json": "application/json",
                  ".css": "text/css", ".jpg": "image/jpeg" };
  const server = createServer(async (req, res) => {
    const name = new URL(req.url, "http://localhost").pathname.slice(1) || "index.html";
    try {
      res.setHeader("Content-Type", types[path.extname(name)] || "application/octet-stream");
      res.end(await readFile(path.join(site, name)));
    } catch { res.writeHead(404); res.end(); }
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  let browser;
  try {
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage();
    await page.addInitScript(createSimulatedPort, release);
    // Exercise the shipped Transport, including its DTR/RTS handling. Only ROM
    // and stub-loader commands are simulated.
    await page.route("**/vendor/esptool.mjs?real", route => route.fulfill({
      contentType: "text/javascript", path: path.join(site, "vendor/esptool.mjs"),
    }));
    await page.route("**/vendor/esptool.mjs", route => route.fulfill({
      contentType: "text/javascript", body: `
        export { Transport } from "./esptool.mjs?real";
        export class ESPLoader {
          chip = {CHIP_NAME: "ESP32-S3", getChipFeatures: async () => ["Embedded PSRAM 8MB"]};
          async main() {}
          async detectFlashSize() { return "8MB"; }
          async getSecurityInfo() { return {parsedFlags:{SECURE_BOOT_EN:false}, flashCryptCnt:0}; }
          async writeFlash(config) {
            if (config.eraseAll) throw Error("Unexpected full erase");
            for (const [i,file] of config.fileArray.entries()) {
              const meta=window.sim.release.flash[i];
              if (file.address!==meta.address || file.data.byteLength!==meta.bytes)
                throw Error("Unexpected flash layout");
              window.sim.flash.push(file.address);
            }
          }
          async flashMd5sum(address,size) {
            return window.sim.release.flash.find(e => e.address===address && e.bytes===size).md5;
          }
        }`,
    }));
    await page.goto("http://127.0.0.1:" + server.address().port);
    const status = page.locator("#status");
    const waitText = text => page.getByText(text, {exact:true}).waitFor({timeout:30000});
    await waitText("Ready to connect.");
    assert.equal(await page.locator("#install").isDisabled(), true);
    await page.locator("#confirm").check();
    await page.locator("#install").click();
    // Simulated disconnect in the body of the second transfer.
    await status.filter({hasText:"USB disconnected"}).waitFor();
    assert.equal(await page.evaluate(() => window.sim.running), true);
    assert.deepEqual(await page.evaluate(() => window.sim.saved), [0]);
    await page.locator("#resume").click();
    await waitText("PocketGPT is ready. Type your own question on the round display.");
    assert.deepEqual(await page.evaluate(() => window.sim.saved), [0,1,2,3]);
    assert.deepEqual(await page.evaluate(() => window.sim.flash), release.flash.map(e => e.address));
    assert.equal(await page.locator("#replies li").count(), 1);
    await page.locator("#benchmark").click();
    await waitText("Board test passed.");
    assert.equal(await page.locator("#replies li").count(), 6);
    const reportEvent=page.waitForEvent("download");
    await page.locator("#save").click();
    const report=JSON.parse(await readFile(await (await reportEvent).path()));
    assert.equal(report.completed,true);
    assert.equal(report.firmware_revision,release.revision);
    assert.equal(report.runs.length,6);
    await page.evaluate(() => { window.sim.empty=true; });
    await page.locator("#test").click();
    await status.filter({hasText:"empty answer"}).waitFor();
    console.log("Packaged browser install, interrupted transfer, retry, six prompts, report, and failure passed.");
  } finally {
    if (browser) await browser.close();
    await new Promise(resolve => server.close(resolve));
  }
}

function createSimulatedPort(release) {
  const sim=window.sim={release,saved:[],flash:[],interrupt:true,empty:false,running:false};
  const encoder=new TextEncoder();
  const decoder=new TextDecoder();
  let dtr = false, rts = false, assertedAt = 0;
  const port={
    getInfo() { return {usbVendorId: 0x303a, usbProductId: 0x1001}; },
    async setSignals(signals) {
      dtr = signals.dataTerminalReady ?? dtr;
      if (signals.requestToSend === undefined) return;
      const next = signals.requestToSend;
      if (next && !rts) assertedAt = performance.now();
      if (!next && rts && !dtr && performance.now() - assertedAt >= 100 && sim.flash.length === release.flash.length)
        sim.running = true;
      rts = next;
    },
    async open() {
      if (!sim.running) throw new Error("The chip is still in the bootloader.");
      let reader,entry,buffer,offset=0;
      const say=line => reader.enqueue(encoder.encode(line+"\n"));
      const need=() => say("PG CARD NEED "+entry.index+" "+offset+" "+Math.min(4096,entry.bytes-offset));
      this.readable=new ReadableStream({start(c){reader=c;}});
      this.writable=new WritableStream({async write(bytes){
        if (entry) {
          buffer.set(bytes,offset); offset+=bytes.length;
          if (entry.index===1 && sim.interrupt) {
            sim.interrupt=false;entry=null;
            reader.error(new DOMException("USB disconnected during card transfer.", "NetworkError"));
            return;
          }
          if (offset<buffer.length) {need();return;}
          const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",buffer)),
            n=>n.toString(16).padStart(2,"0")).join("");
          if (hash!==entry.sha256) throw Error("Wrong bytes received");
          sim.saved.push(entry.index);say("PG CARD OK "+entry.index);entry=null;
          return;
        }
        const command=decoder.decode(bytes).trim();
        if (command==="!status" || command==="!card-boot") {
          const ready=sim.saved.length===4;
          say("PG UI v=flash-psram-round board_ok=1 card_protocol=1 build="+release.revision+
              (ready?" state=ready ready=1":" state=tokenizer ready=0"));
        } else if (command.startsWith("!card ")) {
          const i=Number(command.slice(6));
          if (sim.saved.includes(i)) {say("PG CARD OK "+i);return;}
          entry=release.card[i];buffer=new Uint8Array(entry.bytes);offset=0;need();
        } else {
          say("PG INPUT source=serial "+command);
          say("PG UI ANSWER prefill_us=100 first_us=110 total_us=140 ready_us=150 ids=220,6");
          say("PG TEXT "+(sim.empty?"":"Test response."));
        }
      }});
    },
    async close() {},
  };
  Object.defineProperty(navigator,"serial",{configurable:true,value:{requestPort:async()=>Object.create(port)}});
}

if (require.main===module) {
  check(path.resolve(process.argv[2])).catch(error=>{console.error(error);process.exitCode=1;});
} else {
  module.exports={createSimulatedPort};
}

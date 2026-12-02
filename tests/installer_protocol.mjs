import test from "node:test";
import assert from "node:assert/strict";
import { ask, SerialLines, status, writeCardFile } from "../installer/protocol.mjs";
import { flashBoard, validateRelease, loadAssets } from "../installer/release.mjs";

function device(lines) {
  return { sent: [], data: [],
    send(text) { this.sent.push(text); },
    binary(b) { this.data.push(...b); },
    next() { if (!lines.length) throw new Error("Timeout"); return lines.shift(); }
  };
}
const ready = "PG UI v=flash-psram-round board_ok=1 state=ready ready=1 sd_mounted=0 card_protocol=1";
const answer = "PG UI ANSWER prefill_us=50 total_us=300 first_us=100 ready_us=320 ids=20,21,6";
test("identifies XIAO and preserves the reported boot state", async () => {
  const link = device(["PG BOOT flash", ready]);
  assert.equal((await status(link)).state, "ready");
  assert.deepEqual(link.sent, ["!status"]);
  await assert.rejects(status(device([ready.replace("flash-psram-round", "devkit")])), /supported/);
});
test("a reply belongs to this request and excludes termination tokens", async () => {
  const link = device(["PG TEXT old", "PG INPUT source=touch hello", answer, "PG TEXT previous",
                       "PG INPUT source=serial hello", answer, "PG TEXT Hi."]);
  assert.deepEqual(await ask(link,"hello"),{prompt:"hello",reply:"Hi.",text_tokens:2,prefill_us:50,
    first_token_us:100,generation_us:250,ready_us:320});
});
test("empty, failed, restarted, timed out and malformed generations fail", async () => {
  for (const body of [[answer, "PG TEXT "], ["PG ERR generation"], ["PG UI INPUT_ERROR"], ["PG BOOT flash"],
                       [answer.replace("20,21,6", "6")], [answer.replace("total_us=300","total_us=25")],
                       ["PG TEXT Hi."], []])
    await assert.rejects(ask(device(["PG INPUT source=serial hello", ...body]),"hello"));
});
test("card chunks are bounded, ordered and accepted only with explicit acknowledgement", async () => {
  const link = device(["PG CARD NEED 1 0 2","PG CARD NEED 1 2 1","PG CARD OK 1"]);
  await writeCardFile(link,{index:1},Uint8Array.of(2,3,4),()=>{});
  assert.deepEqual(link.sent,["!card 1"]); assert.deepEqual(link.data,[2,3,4]);
  const skip=device(["PG CARD OK 1"]);
  await writeCardFile(skip,{index:1},new Uint8Array(3),()=>{});
  assert.deepEqual(skip.data,[]);
  for (const lines of [["PG CARD NEED 2 0 3"],["PG CARD NEED 1 1 3"],["PG CARD NEED 1 0 4"],
                       ["PG CARD NEED 1 0 2","PG CARD OK 1"],["PG ERR card 1 checksum"]])
    await assert.rejects(writeCardFile(device(lines),{index:1},new Uint8Array(3),()=>{}));
});
test("serial stream frames fragmented UTF-8 and releases both locks", async () => {
  let reader, closed=false;
  const port={readable:new ReadableStream({start(c){reader=c;}}),writable:new WritableStream(),async close(){closed=true;}};
  const link=new SerialLines(port);
  const bytes=new TextEncoder().encode("PG TEXT café\r\nsecond\n");
  reader.enqueue(bytes.slice(0,12));reader.enqueue(bytes.slice(12));
  assert.equal(await link.next(100),"PG TEXT café");assert.equal(await link.next(100),"second");
  await assert.rejects(link.next(2),/Timed out/);
  await link.close();assert.ok(closed);assert.ok(!port.readable.locked && !port.writable.locked);
});
function stubFlasher(options) {
  const events=[];
  class Transport {
    async setDTR(value) { events.push("DTR " + value); }
    async setRTS(value) {
      events.push("RTS " + value);
      if (value && options.failReset) throw new Error("port lost");
    }
    async disconnect() {
      events.push("disconnect");
      if (options.disappears) throw new Error("already disconnected");
    }
  }
  class ESPLoader {
    constructor(){ this.chip={CHIP_NAME:options.chip||"ESP32-S3",getChipFeatures:async()=>["Embedded PSRAM 8MB (AP_3v3)"]}; }
    async main(){} async detectFlashSize(){return options.size||"8MB";}
    async getSecurityInfo(){return {parsedFlags:{SECURE_BOOT_EN:!!options.secure},flashCryptCnt:0};}
    async writeFlash(config){assert.equal(config.eraseAll,false);events.push("write");}
    async flashMd5sum(addr){events.push("verify "+addr);return options.hash||"good";}
  }
  return {events, importTool:async()=>({ESPLoader,Transport})};
}
const flash={flash:[{address:0,bytes:4,md5:"good",path:"test"}]};
test("flash is read back before reset and the port is released",async()=>{
  const f=stubFlasher({});await flashBoard({},flash,[new Uint8Array(4)],()=>{},f.importTool);
  assert.deepEqual(f.events,["write","verify 0","DTR false","RTS true","RTS false","disconnect"]);
});
test("reset failure releases RTS and offers a recovery path without reflashing", async () => {
  const f = stubFlasher({failReset: true, disappears: true});
  await assert.rejects(flashBoard({}, flash, [new Uint8Array(4)], () => {}, f.importTool),
    /Flash verified.*Finish card setup.*port lost/);
  assert.deepEqual(f.events, ["write","verify 0","DTR false","RTS true","RTS false","disconnect"]);
});
test("a verified reset tolerates the old USB port disappearing on close", async () => {
  const f = stubFlasher({disappears: true});
  await flashBoard({readable: null, writable: null}, flash, [new Uint8Array(4)], () => {}, f.importTool);
});
test("wrong hardware and a secured board are rejected before writing", async()=>{
  for(const input of [{chip:"ESP32-C3"},{size:"16MB"},{secure:true}]){
    const f=stubFlasher(input);await assert.rejects(flashBoard({},flash,[],()=>{},f.importTool));
    assert.deepEqual(f.events,["disconnect"]);
  }
});
test("a failed flash readback prevents a success reset", async()=>{
  const f=stubFlasher({hash:"bad"});await assert.rejects(flashBoard({},flash,[new Uint8Array(4)],()=>{},f.importTool),/readback/);
  assert.deepEqual(f.events,["write","verify 0","disconnect"]);
});
test("release checks refuse external asset URLs and mismatched payload bytes", async()=>{
  assert.throws(()=>validateRelease({schema:1,board:"xiao-flash-psram",revision:"a".repeat(40),
    flash:Array(4).fill({path:"https://elsewhere.invalid/data"}),card:Array(4)}),/Invalid release/);
  const old=globalThis.fetch;
  try {globalThis.fetch=async()=>new Response(Uint8Array.of(1,2));
    await assert.rejects(loadAssets([{path:"local.bin",bytes:2,sha256:"0".repeat(64)}]),/Checksum/);
  } finally {globalThis.fetch=old;}
});

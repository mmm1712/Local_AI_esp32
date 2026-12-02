const flashLayout = [
  ["bootloader.bin", 0, 0x8000], ["partitions.bin", 0x8000, 0x1000],
  ["firmware.bin", 0x10000, 0xa0000], ["model.bin", 0xb0000, 0x740000],
];
const tokenizerFolder = "pocketgpt_xiao_told191130_v1/";
const cardLayout = [
  ["tokenizer_normalizer.bin", 240019], ["tokenizer_encoder.bin", 67147],
  ["tokenizer_decoder.bin", 51357], ["PocketGPT-q3-e368e961.bin", 6871392],
];

function checkAsset(e, name, limit) {
  if (!e || e.path !== "assets/" + name || !Number.isSafeInteger(e.bytes) ||
      e.bytes < 1 || e.bytes > limit || !/^[a-f0-9]{64}$/.test(e.sha256))
    throw new Error("Invalid release entry for " + name);
}

export function validateRelease(release) {
  if (release?.schema !== 1 || release.board !== "xiao-flash-psram" ||
      !/^[a-f0-9]{40}(?:[a-f0-9]{24})?$/.test(release.revision) || release.flash?.length !== 4 || release.card?.length !== 4)
    throw new Error("Unsupported PocketGPT release.");
  flashLayout.forEach(([name, address, limit], i) => {
    const e = release.flash[i];
    checkAsset(e, name, limit);
    if (e.address !== address || e.bytes % 4 || !/^[a-f0-9]{32}$/.test(e.md5) ||
        (name === "model.bin" && e.bytes !== limit)) throw new Error("Incorrect flash layout for " + name);
  });
  cardLayout.forEach(([name, bytes], i) => {
    const e = release.card[i];
    checkAsset(e, name, bytes);
    const destination = i < 3 ? tokenizerFolder + name : name;
    if (e.index !== i || e.bytes !== bytes || e.destination !== destination) throw new Error("Incorrect card layout.");
  });
  return release;
}

export async function loadRelease() {
  const response = await fetch("./release.json", { cache: "no-store" });
  if (!response.ok) throw new Error("The installer release is unavailable.");
  return validateRelease(await response.json());
}

export async function loadAssets(entries) {
  return Promise.all(entries.map(async e => {
    const response = await fetch("./" + e.path);
    if (!response.ok) throw new Error("Could not download " + e.path);
    const data = new Uint8Array(await response.arrayBuffer());
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    const hash = Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
    if (data.length !== e.bytes || hash !== e.sha256) throw new Error("Checksum failed for " + e.path);
    return data;
  }));
}

export async function flashBoard(port, release, images, progress, importTool = () => import("./vendor/esptool.mjs")) {
  const { ESPLoader, Transport } = await importTool();
  const transport = new Transport(port, false);
  const terminal = { clean() {}, write() {}, writeLine() {} };
  const loader = new ESPLoader({ transport, terminal, romBaudrate: 115200, baudrate: 460800 });
  let failure;
  let verified = false;
  try {
    await loader.main();
    if (loader.secureDownloadMode || loader.chip.CHIP_NAME !== "ESP32-S3" ||
        await loader.detectFlashSize() !== "8MB") throw new Error("An ESP32-S3 with 8 MB of flash is required.");
    const security = await loader.getSecurityInfo();
    if (security.parsedFlags.SECURE_BOOT_EN || security.flashCryptCnt !== 0)
      throw new Error("This release requires a board without secure boot or a configured flash-encryption counter.");
    const features = await loader.chip.getChipFeatures(loader);
    if (!features.some(f => f.startsWith("Embedded PSRAM 8MB")))
      throw new Error("The expected 8 MB of embedded PSRAM could not be confirmed.");
    await loader.writeFlash({
      fileArray: release.flash.map((entry, i) => ({ address: entry.address, data: images[i] })),
      flashMode: "keep", flashFreq: "keep", flashSize: "keep",
      eraseAll: false, compress: true, reportProgress: progress,
    });
    for (const entry of release.flash) {
      const digest = await loader.flashMd5sum(entry.address, entry.bytes);
      if (digest.toLowerCase() !== entry.md5) throw new Error("Flash readback failed for " + entry.path);
    }
    verified = true;
    // esptool-js 0.7.1 only releases RTS in HardReset. Pulse it explicitly
    // with the boot strap released so the S3 starts the verified application.
    await transport.setDTR(false);
    try {
      await transport.setRTS(true);
      await new Promise(resolve => setTimeout(resolve, 200));
    } finally {
      await transport.setRTS(false);
    }
    await new Promise(resolve => setTimeout(resolve, 200));
  } catch (error) {
    failure = error;
  }
  try {
    await transport.disconnect();
  } catch (error) {
    // Native USB can disappear during a successful application reset.
    if (!verified || port.readable || port.writable) failure ??= error;
  }
  if (failure) {
    if (!verified) throw failure;
    throw new Error("Flash verified. Press RESET on the XIAO, reconnect USB, then choose Finish card setup. " +
                    failure.message, { cause: failure });
  }
}

const encoder = new TextEncoder();
export const prompts = ["hello", "how are you?", "what can you do?"];

export class SerialLines {
  constructor(port) {
    this.port = port;
    this.reader = port.readable.getReader();
    this.writer = port.writable.getWriter();
    this.queue = [];
    this.waiter = null;
    this.failure = null;
    this.pump = this.readLoop();
  }

  async readLoop() {
    const decoder = new TextDecoder();
    let pending = "";
    try {
      while (true) {
        const { value, done } = await this.reader.read();
        if (done) throw new Error("USB disconnected.");
        pending += decoder.decode(value, { stream: true });
        let end;
        while ((end = pending.indexOf("\n")) >= 0) {
          const line = pending.slice(0, end).replace(/\r$/, "");
          pending = pending.slice(end + 1);
          if (this.waiter) this.waiter.resolve(line);
          else this.queue.push(line);
        }
        if (pending.length > 8192 || this.queue.length > 512) throw new Error("Unexpected USB stream.");
      }
    } catch (error) {
      this.failure = error;
      this.waiter?.reject(error);
    } finally {
      this.reader.releaseLock();
    }
  }

  next(timeout) {
    if (timeout <= 0) return Promise.reject(new Error("Timed out waiting for the XIAO."));
    if (this.queue.length) return Promise.resolve(this.queue.shift());
    if (this.failure) return Promise.reject(this.failure);
    return new Promise((resolve, reject) => {
      const finish = (callback, value) => {
        clearTimeout(timer);
        this.waiter = null;
        callback(value);
      };
      const timer = setTimeout(() => finish(reject, new Error("Timed out waiting for the XIAO.")), timeout);
      this.waiter = { resolve: line => finish(resolve, line), reject: error => finish(reject, error) };
    });
  }

  async send(text) { await this.writer.write(encoder.encode(text + "\n")); }
  async binary(bytes) { await this.writer.write(bytes); }

  async close() {
    try { if (!this.failure) await this.reader.cancel(); }
    finally {
      await this.pump;
      this.writer.releaseLock();
      await this.port.close();
    }
  }
}

function fields(line) {
  return Object.fromEntries(line.split(" ").filter(x => x.includes("=")).map(x => x.split("=", 2)));
}

async function readLine(link, deadline) {
  const left = deadline - Date.now();
  if (left <= 0) throw new Error("Timed out waiting for the XIAO.");
  const line = await link.next(left);
  if (/^PG (ERR\b|UI INPUT_ERROR\b)/.test(line)) throw new Error(line);
  return line;
}

export async function status(link, command = "!status") {
  await link.send(command);
  const deadline = Date.now() + 60000;
  while (true) {
    const line = await readLine(link, deadline);
    if (!line.startsWith("PG UI v=")) continue;
    const state = fields(line);
    if (state.v !== "flash-psram-round" || state.board_ok !== "1") throw new Error("This is not the supported XIAO firmware.");
    return state;
  }
}

export async function writeCardFile(link, entry, bytes, progress) {
  let offset = 0;
  await link.send("!card " + entry.index);
  let deadline = Date.now() + 60000;
  while (true) {
    const line = await readLine(link, deadline);
    if (line === "PG CARD OK " + entry.index) {
      if (offset !== 0 && offset !== bytes.length) throw new Error("The transfer ended before all bytes were sent.");
      progress(bytes.length);
      return;
    }
    if (!line.startsWith("PG CARD ")) continue;
    const match = /^PG CARD NEED (\d+) (\d+) (\d+)$/.exec(line);
    if (!match || +match[1] !== entry.index || +match[2] !== offset) throw new Error("Unexpected microSD transfer request.");
    const count = +match[3];
    if (count < 1 || count > 4096 || offset + count > bytes.length) throw new Error("Invalid microSD chunk size.");
    await link.binary(bytes.subarray(offset, offset + count));
    offset += count;
    progress(offset);
    deadline = Date.now() + 60000;
  }
}

export async function ask(link, prompt) {
  const deadline = Date.now() + 120000;
  await link.send(prompt);
  let active = false;
  let timing;
  while (true) {
    const line = await readLine(link, deadline);
    if (line.startsWith("PG BOOT ")) throw new Error("The board restarted during the prompt.");
    if (line.startsWith("PG INPUT ")) {
      active = line === "PG INPUT source=serial " + prompt;
      timing = undefined;
    } else if (active && line.startsWith("PG UI ANSWER ")) {
      const data = fields(line);
      if (!/^\d+(,\d+)*$/.test(data.ids ?? "")) throw new Error("Missing generated token IDs.");
      const tokens = data.ids.split(",").map(Number).filter(n => n >= 10).length;
      const values = ["prefill_us", "first_us", "total_us", "ready_us"].map(key =>
        /^\d+$/.test(data[key] ?? "") ? Number(data[key]) : NaN);
      const [prefill, first, total, ready] = values;
      if (!tokens || !values.every(Number.isSafeInteger) || total < prefill || ready < total)
        throw new Error("The XIAO returned incomplete timing or token data.");
      timing = { text_tokens: tokens, prefill_us: prefill, first_token_us: first,
                 generation_us: total - prefill, ready_us: ready };
    } else if (active && /^PG TEXT(?: |$)/.test(line)) {
      const reply = line.slice(7).trim();
      if (!timing || !reply) throw new Error("The XIAO returned an incomplete or empty answer.");
      return { prompt, reply, ...timing };
    }
  }
}

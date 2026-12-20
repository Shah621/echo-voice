// Mic capture -> 16 kHz PCM16 chunks (20 ms) and a jitter-tolerant playback queue that can be flushed on barge-in.
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / 16000; this.buf = []; this.acc = 0; }
  process(inputs) {
    const ch = inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {          // simple decimation with averaging
      this.acc += 1;
      if (this.acc >= this.ratio) { this.acc -= this.ratio; this.buf.push(ch[i]); }
    }
    while (this.buf.length >= 320) {
      const out = new Int16Array(320);
      for (let i = 0; i < 320; i++) out[i] = Math.max(-1, Math.min(1, this.buf[i])) * 32767;
      this.buf = this.buf.slice(320);
      this.port.postMessage(out.buffer, [out.buffer]);
    }
    return true;
  }
}
class Player extends AudioWorkletProcessor {
  constructor() {
    super(); this.queue = []; this.offset = 0;
    this.port.onmessage = (e) => {
      if (e.data === "flush") { this.queue = []; this.offset = 0; return; }
      this.queue.push(new Float32Array(e.data));
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      if (!this.queue.length) { out[i] = 0; continue; }
      const head = this.queue[0];
      out[i] = head[this.offset++];
      if (this.offset >= head.length) { this.queue.shift(); this.offset = 0; }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
registerProcessor("player", Player);

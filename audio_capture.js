// Capture only. Resample mono input to 16 kHz, posting 20 ms packets without audio output.
class VidyaCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet=new Float32Array(320);
    this.index=this.phase=this.total=this.count=0;
  }
  process(inputs) {
    const mono=inputs[0]?.[0];
    if (!mono) return true;
    for (let i=0;i<mono.length;i++) {
      this.total+=mono[i];
      this.count++;
      this.phase+=16000;
      if (this.phase<sampleRate) continue;
      this.phase-=sampleRate;
      this.packet[this.index++]=Math.max(-1,Math.min(1,this.total/this.count));
      this.total=this.count=0;
      if (this.index===320) {
        this.port.postMessage(this.packet,[this.packet.buffer]);
        this.packet=new Float32Array(320);
        this.index=0;
      }
    }
    return true;
  }
}
registerProcessor('vidya-capture',VidyaCapture);

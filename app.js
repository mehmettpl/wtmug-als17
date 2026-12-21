/* Ses İzi — Ana uygulama (tek dosya: worklet + worker gömülü) */

const WORKLET_CODE = `
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(1024);
    this.offset = 0;
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];
    for (let i = 0; i < ch.length; i++) {
      this.buffer[this.offset++] = ch[i];
      if (this.offset >= this.buffer.length) {
        this.port.postMessage(this.buffer.slice());
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('capture-processor', CaptureProcessor);
`;

const DSP_WORKER_CODE = `
const CFG = {
  outRate: 16000,
  frameLen: 400,
  hopLen: 160,
  preRollFrames: 140,
  learnTargetSecAuto: 5,
  learnTargetSecManual: 2.5,
  hangoverFrames: 50,
  enterTh: 0.72,
  exitTh: 0.55,
  smoothAlpha: 0.3,
  numMel: 24,
  numMfcc: 12,
  fftSize: 512,
  hpfCutoff: 100,
  speechBandLo: 300,
  speechBandHi: 3400,
  speechStreakReqAuto: 6,
  speechStreakReqManual: 4,
  speechHangover: 30,
  speechHangoverManual: 3,
  periodicityMin: 0.40,
  f0Min: 65,
  f0Max: 380,
  manualDelayMs: 120,
  speechBandRatioMin: 0.38
};

let inRate = 48000;
let ratio = inRate / CFG.outRate;
let resamplePos = 0, resampleLast = 0;

let noiseFloor = -70;
let noiseInit = false;

let mode = 'idle';
let manualActive = false;
let manualStartTime = 0;
let sensitivity = 'normal';
let activeProfile = null;

let learnFrames = [];
let learnSpeechSec = 0;

let caught = false;
let smoothScore = 0;
let hangover = 0;
let speechStreak = 0;
let speechHangoverCounter = 0;

const preRollBlocks = [];
let recBlocks = [];
let recStart = 0;
let recActive = false;

let hpfX1 = 0, hpfX2 = 0, hpfY1 = 0, hpfY2 = 0;
const HPF_B = (() => {
  const fs = CFG.outRate, fc = CFG.hpfCutoff, Q = 0.70710678;
  const w0 = 2 * Math.PI * fc / fs;
  const alpha = Math.sin(w0) / (2 * Q);
  const cosw = Math.cos(w0);
  const b0 = (1 + cosw) / 2;
  const b1 = -(1 + cosw);
  const b2 = (1 + cosw) / 2;
  const a0 = 1 + alpha;
  const a1 = -2 * cosw;
  const a2 = 1 - alpha;
  return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
})();

function applyHPF(input) {
  const out = new Float32Array(input.length);
  const [b0, b1, b2, a1, a2] = HPF_B;
  for (let i = 0; i < input.length; i++) {
    const x = input[i];
    const y = b0 * x + b1 * hpfX1 + b2 * hpfX2 - a1 * hpfY1 - a2 * hpfY2;
    hpfX2 = hpfX1; hpfX1 = x;
    hpfY2 = hpfY1; hpfY1 = y;
    out[i] = y;
  }
  return out;
}

const melFilters = buildMelFilters(CFG.numMel, CFG.fftSize, CFG.outRate, 0, CFG.outRate / 2);
const hamming = buildHamming(CFG.frameLen);
const dctTable = buildDCT(CFG.numMel, CFG.numMfcc);

function hzToMel(hz) { return 2595 * Math.log10(1 + hz / 700); }
function melToHz(m) { return 700 * (Math.pow(10, m / 2595) - 1); }

function buildMelFilters(n, fftN, sr, low, high) {
  const loMel = hzToMel(low), hiMel = hzToMel(high);
  const pts = [];
  for (let i = 0; i < n + 2; i++) pts.push(loMel + (hiMel - loMel) * i / (n + 1));
  const hz = pts.map(melToHz);
  const bins = hz.map((h) => Math.floor((fftN + 1) * h / sr));
  const filters = [];
  for (let i = 0; i < n; i++) {
    const f = new Float32Array(fftN / 2 + 1);
    const a = bins[i], b = bins[i + 1], c = bins[i + 2];
    for (let k = a; k < b; k++) f[k] = (k - a) / Math.max(1, b - a);
    for (let k = b; k < c; k++) f[k] = (c - k) / Math.max(1, c - b);
    filters.push(f);
  }
  return filters;
}

function buildHamming(n) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1));
  return w;
}

function buildDCT(nIn, nOut) {
  const t = new Float32Array(nIn * nOut);
  for (let k = 0; k < nOut; k++)
    for (let n = 0; n < nIn; n++)
      t[k * nIn + n] = Math.cos(Math.PI * k * (n + 0.5) / nIn);
  return t;
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wR = Math.cos(ang), wI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cR = 1, cI = 0;
      for (let j = 0; j < len / 2; j++) {
        const uR = re[i + j], uI = im[i + j];
        const vR = re[i + j + len / 2] * cR - im[i + j + len / 2] * cI;
        const vI = re[i + j + len / 2] * cI + im[i + j + len / 2] * cR;
        re[i + j] = uR + vR; im[i + j] = uI + vI;
        re[i + j + len / 2] = uR - vR; im[i + j + len / 2] = uI - vI;
        const nR = cR * wR - cI * wI; cI = cR * wI + cI * wR; cR = nR;
      }
    }
  }
}

function resampleChunk(input) {
  const out = [];
  while (resamplePos < input.length) {
    const i = Math.floor(resamplePos);
    const frac = resamplePos - i;
    const s0 = i === 0 ? resampleLast : input[i - 1];
    const s1 = input[i];
    out.push(s0 + (s1 - s0) * frac);
    resamplePos += ratio;
  }
  resamplePos -= input.length;
  resampleLast = input[input.length - 1];
  return new Float32Array(out);
}

let qBuf = new Float32Array(0);
let qLen = 0;

function pushSamples(s) {
  const need = qLen + s.length;
  if (qBuf.length < need) {
    const nb = new Float32Array(Math.max(need, qBuf.length * 2));
    nb.set(qBuf.subarray(0, qLen));
    qBuf = nb;
  }
  qBuf.set(s, qLen);
  qLen = need;
}

function pullFrame() {
  if (qLen < CFG.frameLen) return null;
  const frame = qBuf.slice(0, CFG.frameLen);
  qBuf.copyWithin(0, CFG.hopLen, qLen);
  qLen -= CFG.hopLen;
  return frame;
}

function computeFeatures(frame) {
  let energy = 0;
  for (let i = 0; i < frame.length; i++) energy += frame[i] * frame[i];
  energy /= frame.length;
  const db = 10 * Math.log10(energy + 1e-12);

  const rawWin = new Float32Array(frame.length);
  for (let i = 0; i < frame.length; i++) rawWin[i] = frame[i] * hamming[i];
  const reRaw = new Float32Array(CFG.fftSize);
  const imRaw = new Float32Array(CFG.fftSize);
  reRaw.set(rawWin);
  fft(reRaw, imRaw);
  const loBin = Math.max(1, Math.floor(CFG.speechBandLo * CFG.fftSize / CFG.outRate));
  const hiBin = Math.min(CFG.fftSize / 2, Math.ceil(CFG.speechBandHi * CFG.fftSize / CFG.outRate));
  let totalPow = 0, speechPow = 0;
  for (let k = 0; k < CFG.fftSize / 2 + 1; k++) {
    const p = reRaw[k] * reRaw[k] + imRaw[k] * imRaw[k];
    totalPow += p;
    if (k >= loBin && k <= hiBin) speechPow += p;
  }
  const speechBandRatio = totalPow > 0 ? speechPow / totalPow : 0;

  const pre = new Float32Array(frame.length);
  pre[0] = frame[0];
  for (let i = 1; i < frame.length; i++) pre[i] = frame[i] - 0.97 * frame[i - 1];

  const win = new Float32Array(frame.length);
  for (let i = 0; i < frame.length; i++) win[i] = pre[i] * hamming[i];

  const re = new Float32Array(CFG.fftSize);
  const im = new Float32Array(CFG.fftSize);
  re.set(win);
  fft(re, im);
  const mag = new Float32Array(CFG.fftSize / 2 + 1);
  for (let k = 0; k < mag.length; k++) mag[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);

  const melE = new Float32Array(CFG.numMel);
  for (let m = 0; m < CFG.numMel; m++) {
    let s = 0;
    const f = melFilters[m];
    for (let k = 0; k < mag.length; k++) s += mag[k] * mag[k] * f[k];
    melE[m] = Math.log(s + 1e-10);
  }

  const mfcc = new Float32Array(CFG.numMfcc);
  for (let k = 0; k < CFG.numMfcc; k++) {
    let s = 0;
    const off = k * CFG.numMel;
    for (let n = 0; n < CFG.numMel; n++) s += melE[n] * dctTable[off + n];
    mfcc[k] = s;
  }

  let f0 = 0;
  let periodicity = 0;
  const minLag = Math.floor(CFG.outRate / 400);
  const maxLag = Math.floor(CFG.outRate / 60);
  let bestLag = 0, bestVal = 0;
  let e0 = 0;
  for (let i = 0; i < frame.length; i++) e0 += frame[i] * frame[i];
  if (e0 > 1e-6) {
    for (let lag = minLag; lag < Math.min(maxLag, frame.length - 1); lag++) {
      let s = 0;
      for (let i = 0; i < frame.length - lag; i++) s += frame[i] * frame[i + lag];
      const norm = s / (e0 + 1e-9);
      if (norm > bestVal) { bestVal = norm; bestLag = lag; }
    }
    periodicity = bestVal;
    if (bestVal > 0.3 && bestLag > 0) f0 = CFG.outRate / bestLag;
  }

  return { mfcc, f0, energy, db, speechBandRatio, periodicity };
}

function updateVad(db, speechBandRatio, f0, periodicity) {
  const isManual = (mode === 'learn-manual');

  if (isManual) {
    // Butona basılı DEĞİLKEN gerçek oda gürültüsünü sürekli öğren
    if (!manualActive) {
      if (!noiseInit) {
        noiseFloor = db;
        noiseInit = true;
      } else {
        noiseFloor = noiseFloor * 0.85 + db * 0.15;
      }
      return false;
    }

    // Butona basılıyken: gerçek oda gürültüsünün +10 dB üstü konuşma sayılır
    const threshold = noiseFloor + 10;
    return db > threshold;
  }

  // Otomatik ve Yakalama modu
  const margin = sensitivity === 'far' ? 6 : 8;
  const absMin = sensitivity === 'far' ? -50 : -42;
  const energyOk = db > noiseFloor + margin && db > absMin;
  const bandOk = speechBandRatio > 0.40;
  const periodicOk = periodicity >= 0.42 && f0 >= 65 && f0 <= 380;
  const isSpeech = energyOk && bandOk && periodicOk;

  if (!isSpeech) {
    if (!noiseInit) {
      noiseFloor = db;
      noiseInit = true;
    } else if (db < noiseFloor) {
      noiseFloor = noiseFloor * 0.95 + db * 0.05;
    } else {
      noiseFloor = noiseFloor * 0.999 + db * 0.001;
    }
  }
  return isSpeech;
}

function matchScore(feat, profile) {
  if (!profile) return 0;
  let dot = 0, nA = 0, nB = 0;
  for (let i = 0; i < CFG.numMfcc; i++) {
    const z = (feat.mfcc[i] - profile.mfccMean[i]) / (profile.mfccStd[i] + 1e-6);
    dot += z * profile.mfccMeanNorm[i];
    nA += z * z; nB += profile.mfccMeanNorm[i] * profile.mfccMeanNorm[i];
  }
  const cos = dot / (Math.sqrt(nA * nB) + 1e-9);
  let s = (cos + 1) / 2;
  if (feat.f0 > 0 && profile.f0Mean > 0) {
    const d = Math.abs(feat.f0 - profile.f0Mean) / (profile.f0Mean + 1e-6);
    s *= Math.max(0, 1 - d * 0.8);
  }
  return Math.max(0, Math.min(1, s));
}

function startRecording() {
  recBlocks = preRollBlocks.slice();
  recStart = Date.now();
  recActive = true;
}

function finalizeRecording() {
  if (!recActive) return;
  recActive = false;
  if (recBlocks.length === 0) return;

  let total = 0;
  for (const b of recBlocks) total += b.length;
  const pcm = new Float32Array(total);
  let o = 0;
  for (const b of recBlocks) { pcm.set(b, o); o += b.length; }

  let mean = 0;
  for (let i = 0; i < pcm.length; i++) mean += pcm[i];
  mean /= pcm.length;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) { pcm[i] -= mean; if (Math.abs(pcm[i]) > peak) peak = Math.abs(pcm[i]); }
  const gain = peak > 0 ? Math.min(0.95 / peak, 8) : 1;
  for (let i = 0; i < pcm.length; i++) pcm[i] = Math.tanh(pcm[i] * gain * 1.05);

  const wav = encodeWav(pcm, CFG.outRate);
  const dur = pcm.length / CFG.outRate;
  const levelDb = 20 * Math.log10(peak + 1e-9);

  self.postMessage({
    type: 'recording',
    wavBuffer: wav,
    duration: dur,
    levelDb,
    caughtAt: recStart,
  }, [wav]);

  recBlocks = [];
}

function encodeWav(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE');
  w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return buf;
}

function checkLearnDone() {
  const targetSec = (mode === 'learn-manual') ? CFG.learnTargetSecManual : CFG.learnTargetSecAuto;
  const pct = Math.min(100, Math.round((learnSpeechSec / targetSec) * 100));
  self.postMessage({ type: 'learnProgress', percent: pct, sec: learnSpeechSec });
  if (learnSpeechSec >= targetSec) {
    const profile = finalizeProfile();
    self.postMessage({ type: 'learnComplete', profile });
    mode = 'idle';
    learnFrames = [];
    learnSpeechSec = 0;
  }
}

function finalizeProfile() {
  const n = learnFrames.length;
  const mean = new Float32Array(CFG.numMfcc);
  const std = new Float32Array(CFG.numMfcc);
  let f0Sum = 0, f0Count = 0;

  for (const f of learnFrames) {
    for (let i = 0; i < CFG.numMfcc; i++) mean[i] += f.mfcc[i];
    if (f.f0 > 0) { f0Sum += f.f0; f0Count++; }
  }
  for (let i = 0; i < CFG.numMfcc; i++) mean[i] /= n;

  for (const f of learnFrames) {
    for (let i = 0; i < CFG.numMfcc; i++) {
      const d = f.mfcc[i] - mean[i];
      std[i] += d * d;
    }
  }
  for (let i = 0; i < CFG.numMfcc; i++) std[i] = Math.sqrt(std[i] / n) + 1e-4;

  let norm = 0;
  for (let i = 0; i < CFG.numMfcc; i++) norm += mean[i] * mean[i];
  norm = Math.sqrt(norm) + 1e-9;
  const meanNorm = new Float32Array(CFG.numMfcc);
  for (let i = 0; i < CFG.numMfcc; i++) meanNorm[i] = mean[i] / norm;

  return {
    mfccMean: Array.from(mean),
    mfccStd: Array.from(std),
    mfccMeanNorm: Array.from(meanNorm),
    f0Mean: f0Count ? f0Sum / f0Count : 0,
    samples: n,
    createdAt: Date.now(),
  };
}

function processFrame(frame) {
  const feat = computeFeatures(frame);
  let speechRaw = updateVad(feat.db, feat.speechBandRatio, feat.f0, feat.periodicity);

  self.postMessage({
    type: 'level',
    db: feat.db,
    noise: noiseFloor,
    mode,
  });

  if (mode === 'learn-manual') {
    if (manualActive && speechRaw) {
      learnFrames.push(feat);
      learnSpeechSec += CFG.hopLen / CFG.outRate;
      checkLearnDone();
    }
    return;
  }

  const streakReq = CFG.speechStreakReqAuto;
  const hangoverReq = CFG.speechHangover;

  if (speechRaw) {
    speechStreak++;
    speechHangoverCounter = 0;
  } else {
    speechHangoverCounter++;
    if (speechHangoverCounter >= hangoverReq) {
      speechStreak = 0;
    }
  }
  const speech = speechStreak >= streakReq;

  if (mode === 'learn-auto') {
    if (speech) {
      learnFrames.push(feat);
      learnSpeechSec += CFG.hopLen / CFG.outRate;
      checkLearnDone();
    }
    return;
  }

  if (mode === 'capture' && activeProfile) {
    const score = matchScore(feat, activeProfile);
    smoothScore = CFG.smoothAlpha * score + (1 - CFG.smoothAlpha) * smoothScore;

    if (!caught && smoothScore >= CFG.enterTh) {
      caught = true; hangover = 0;
      startRecording();
    } else if (caught && smoothScore < CFG.exitTh) {
      hangover++;
      if (hangover >= CFG.hangoverFrames) {
        caught = false;
        finalizeRecording();
      }
    } else if (caught) {
      hangover = 0;
    }

    preRollBlocks.push(frame.slice());
    while (preRollBlocks.length > CFG.preRollFrames) preRollBlocks.shift();
    if (recActive) recBlocks.push(frame.slice());

    self.postMessage({
      type: 'decision',
      caught,
      score: smoothScore,
      db: feat.db,
    });
  }
}

self.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case 'init':
      inRate = m.sampleRate;
      ratio = inRate / CFG.outRate;
      resamplePos = 0; resampleLast = 0;
      qBuf = new Float32Array(0); qLen = 0;
      hpfX1 = hpfX2 = hpfY1 = hpfY2 = 0;
      noiseFloor = -70;
      noiseInit = false;
      speechStreak = 0;
      speechHangoverCounter = 0;
      self.postMessage({ type: 'ready' });
      break;

    case 'setMode':
      mode = m.mode;
      sensitivity = m.sensitivity || 'normal';
      if (m.profile) activeProfile = m.profile;
      speechStreak = 0;
      speechHangoverCounter = 0;
      if (mode === 'capture') {
        learnFrames = []; learnSpeechSec = 0;
        caught = false; smoothScore = 0; hangover = 0;
        preRollBlocks.length = 0; recActive = false;
      }
      if (mode === 'idle') {
        preRollBlocks.length = 0; recActive = false; caught = false;
      }
      break;

    case 'setManualActive':
      manualActive = !!m.active;
      if (manualActive) {
        manualStartTime = performance.now();
        speechStreak = 0;
        speechHangoverCounter = 0;
      }
      break;

    case 'reset':
      learnFrames = []; learnSpeechSec = 0;
      preRollBlocks.length = 0; recActive = false;
      caught = false; smoothScore = 0; hangover = 0;
      speechStreak = 0;
      speechHangoverCounter = 0;
      break;

    case 'processChunk': {
      const input = new Float32Array(m.samples);
      const res = resampleChunk(input);
      const filtered = applyHPF(res);
      pushSamples(filtered);
      for (;;) {
        const frame = pullFrame();
        if (!frame) break;
        processFrame(frame);
      }
      break;
    }
  }
};
`;

// ---------- IndexedDB ----------
const DB_NAME = 'ses-izi';
const DB_VERSION = 1;
const STORE_PROFILES = 'profiles';
const STORE_RECORDINGS = 'recordings';
const STORE_TRANSCRIPTS = 'transcripts';

let dbPromise = null;
function openDB() {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_PROFILES))
        db.createObjectStore(STORE_PROFILES, { keyPath: 'id', autoIncrement: true });
      if (!db.objectStoreNames.contains(STORE_RECORDINGS))
        db.createObjectStore(STORE_RECORDINGS, { keyPath: 'id', autoIncrement: true });
      if (!db.objectStoreNames.contains(STORE_TRANSCRIPTS))
        db.createObjectStore(STORE_TRANSCRIPTS, { keyPath: 'id', autoIncrement: true });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}

async function dbGetAll(store) {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(store, 'readonly');
    const req = tx.objectStore(store).getAll();
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  });
}
async function dbAdd(store, value) {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(store, 'readwrite');
    const req = tx.objectStore(store).add(value);
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  });
}
async function dbPut(store, value) {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(store, 'readwrite');
    const req = tx.objectStore(store).put(value);
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  });
}
async function dbDelete(store, id) {
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(store, 'readwrite');
    const req = tx.objectStore(store).delete(id);
    req.onsuccess = () => res();
    req.onerror = () => rej(req.error);
  });
}

// ---------- Global durum ----------
const state = {
  profiles: [],
  recordings: [],
  transcripts: [],
  activeTab: 'tanit',
  captureTargetId: null,
  filterPersonId: null,
  sensitivity: 'normal',
  language: localStorage.getItem('sesizi.lang') || 'turkish',
  engine: localStorage.getItem('sesizi.engine') || 'whisper-base',
  apiKey: localStorage.getItem('sesizi.apiKey') || '',
  apiEndpoint: localStorage.getItem('sesizi.apiEndpoint') || 'https://api.openai.com/v1/audio/transcriptions',
  apiModel: localStorage.getItem('sesizi.apiModel') || 'whisper-1',
};

// ---------- Yardımcılar ----------
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}
function fmtDate(ts) {
  const d = new Date(ts);
  return d.toLocaleString('tr-TR', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' });
}
function showStatus(msg, kind = '') {
  const el = $('#transcribeStatus');
  el.textContent = msg;
  el.className = 'status-line ' + kind;
  el.classList.remove('hidden');
  if (!msg) el.classList.add('hidden');
}

// ---------- Sekme yönetimi ----------
function switchTab(tab) {
  state.activeTab = tab;
  $$('.tab').forEach((t) => t.classList.toggle('active', t.id === 'tab-' + tab));
  $$('.tabbar button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  if (tab === 'dinle') refreshRecordingsUI();
  if (tab === 'yakala') refreshCaptureTargets();
}

// ---------- Mikrofon + Worklet + Worker ----------
let audioCtx = null;
let mediaStream = null;
let workletNode = null;
let sourceNode = null;
let worker = null;
let wakeLock = null;
let workletBlobURL = null;
let workerBlobURL = null;

async function acquireWakeLock() {
  try {
    if ('wakeLock' in navigator) {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    }
  } catch (e) {}
}
async function releaseWakeLock() {
  try { if (wakeLock) { await wakeLock.release(); wakeLock = null; } } catch {}
}

function getWorkletURL() {
  if (!workletBlobURL) {
    const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
    workletBlobURL = URL.createObjectURL(blob);
  }
  return workletBlobURL;
}
function getWorkerURL() {
  if (!workerBlobURL) {
    const blob = new Blob([DSP_WORKER_CODE], { type: 'application/javascript' });
    workerBlobURL = URL.createObjectURL(blob);
  }
  return workerBlobURL;
}

async function startMic() {
  if (!window.isSecureContext) {
    throw new Error('Mikrofon erişimi için HTTPS gerekli. Uygulamayı HTTPS üzerinden açın.');
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Tarayıcınız mikrofon erişimini desteklemiyor.');
  }

  const constraints = {
    audio: {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    },
    video: false,
  };

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    if (err.name === 'NotAllowedError') throw new Error('Mikrofon izni reddedildi. Tarayıcı ayarlarından izin verin.');
    if (err.name === 'NotFoundError') throw new Error('Cihazda mikrofon bulunamadı.');
    throw new Error('Mikrofon başlatılamadı: ' + err.message);
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  await audioCtx.audioWorklet.addModule(getWorkletURL());

  if (!worker) {
    worker = new Worker(getWorkerURL());
    worker.onmessage = onWorkerMessage;
  }
  worker.postMessage({ type: 'init', sampleRate: audioCtx.sampleRate });

  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioCtx, 'capture-processor');
  workletNode.port.onmessage = (e) => {
    const samples = e.data;
    worker.postMessage({ type: 'processChunk', samples: samples.buffer }, [samples.buffer]);
  };

  sourceNode.connect(workletNode);

  $('#recIndicator').classList.remove('hidden');
  await acquireWakeLock();
}

async function stopMic() {
  try { workletNode?.port?.close?.(); } catch {}
  try { workletNode?.disconnect?.(); } catch {}
  try { sourceNode?.disconnect?.(); } catch {}
  try { mediaStream?.getTracks().forEach((t) => t.stop()); } catch {}
  try { await audioCtx?.close?.(); } catch {}
  audioCtx = null; mediaStream = null; workletNode = null; sourceNode = null;
  $('#recIndicator').classList.add('hidden');
  await releaseWakeLock();
}

let learnMode = null;
let captureMode = false;
let sessionStart = 0;
let sessionTimerHandle = null;
let recordedCount = 0;

function onWorkerMessage(e) {
  const m = e.data;
  switch (m.type) {
    case 'level':
      updateLevelUI(m.db, m.noise, m.mode);
      break;
    case 'learnProgress':
      updateLearnProgress(m.percent, m.sec);
      break;
    case 'learnComplete':
      onLearnComplete(m.profile);
      break;
    case 'decision':
      updateCaptureUI(m);
      break;
    case 'recording':
      onRecording(m);
      break;
  }
}

// ---------- 1. TANIT ----------
function updateLearnProgress(percent, sec) {
  $('#learnBar').style.width = percent + '%';
  $('#learnPercent').textContent = percent + '%';
  $('#learnInfo').textContent = `${sec.toFixed(1)} sn konuşma toplandı`;
  const mBar = $('#manualProgress .bar');
  const mPct = $('#manualPercent');
  if (mBar) mBar.style.width = percent + '%';
  if (mPct) mPct.textContent = percent + '%';
}

async function onLearnComplete(profile) {
  const nextIdx = state.profiles.length + 1;
  const name = `${nextIdx}. kişi`;
  profile.name = name;
  const id = await dbAdd(STORE_PROFILES, profile);
  profile.id = id;
  state.profiles.push(profile);
  renderProfileList();

  await stopLearning();
  await stopMic();

  switchTab('yakala');
  refreshCaptureTargets();
  $('#captureTarget').value = String(id);
  state.captureTargetId = id;
}

async function startAutoLearn() {
  try {
    await startMic();
    worker.postMessage({ type: 'reset' });
    worker.postMessage({ type: 'setMode', mode: 'learn-auto' });
    learnMode = 'auto';
    $('#learnPanel').classList.remove('hidden');
    $('#manualPanel').classList.add('hidden');
    $('#learnStatus').textContent = 'Ortam dinleniyor, temiz konuşma dilimleri toplanıyor…';
    $('#btnAutoLearn').disabled = true;
    $('#btnManualLearn').disabled = true;
  } catch (err) {
    alert(err.message);
  }
}

async function startManualLearn() {
  try {
    await startMic();
    worker.postMessage({ type: 'reset' });
    worker.postMessage({ type: 'setMode', mode: 'learn-manual' });
    learnMode = 'manual';
    $('#manualPanel').classList.remove('hidden');
    $('#learnPanel').classList.add('hidden');
    $('#btnAutoLearn').disabled = true;
    $('#btnManualLearn').disabled = true;
  } catch (err) {
    alert(err.message);
  }
}

async function stopLearning() {
  learnMode = null;
  worker?.postMessage({ type: 'setMode', mode: 'idle' });
  $('#learnPanel').classList.add('hidden');
  $('#manualPanel').classList.add('hidden');
  $('#btnAutoLearn').disabled = false;
  $('#btnManualLearn').disabled = false;
  $('#manualHold').classList.remove('pressed');
}

function resetLearning() {
  worker?.postMessage({ type: 'reset' });
  updateLearnProgress(0, 0);
}

// ---------- Profil listesi ----------
function renderProfileList() {
  const list = $('#profileList');
  list.innerHTML = '';
  if (!state.profiles.length) {
    list.innerHTML = '<p class="muted">Henüz kayıtlı kişi yok.</p>';
    return;
  }
  for (const p of state.profiles) {
    const row = document.createElement('div');
    row.className = 'profile-row';
    row.dataset.id = p.id;
    row.innerHTML = `
      <span class="name">${escapeHtml(p.name)}</span>
      <button class="icon-btn" data-act="rename">Yeniden Adlandır</button>
      <button class="icon-btn danger" data-act="delete">Sil</button>
    `;
    row.querySelector('[data-act=rename]').onclick = () => beginRename(p, row);
    row.querySelector('[data-act=delete]').onclick = () => confirmDeleteProfile(p, row);
    list.appendChild(row);
  }
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function beginRename(p, row) {
  const nameSpan = row.querySelector('.name');
  const input = document.createElement('input');
  input.className = 'name-input';
  input.value = p.name;
  nameSpan.replaceWith(input);
  input.focus();
  input.select();

  const finish = async (save) => {
    if (save && input.value.trim()) {
      p.name = input.value.trim();
      await dbPut(STORE_PROFILES, p);
    }
    renderProfileList();
  };
  input.onblur = () => finish(true);
  input.onkeydown = (e) => {
    if (e.key === 'Enter') input.blur();
    if (e.key === 'Escape') finish(false);
  };
}

function confirmDeleteProfile(p, row) {
  const delBtn = row.querySelector('[data-act=delete]');
  if (delBtn.dataset.confirm !== '1') {
    delBtn.dataset.confirm = '1';
    delBtn.textContent = 'Emin misin?';
    setTimeout(() => {
      if (delBtn.isConnected) { delBtn.dataset.confirm = '0'; delBtn.textContent = 'Sil'; }
    }, 3000);
    return;
  }
  doDeleteProfile(p);
}

async function doDeleteProfile(p) {
  await dbDelete(STORE_PROFILES, p.id);
  state.profiles = state.profiles.filter((x) => x.id !== p.id);
  renderProfileList();
  refreshCaptureTargets();
}

// ---------- 2. YAKALA ----------
function refreshCaptureTargets() {
  const sel = $('#captureTarget');
  sel.innerHTML = '';
  for (const p of state.profiles) {
    const o = document.createElement('option');
    o.value = p.id;
    o.textContent = p.name;
    sel.appendChild(o);
  }
  if (state.captureTargetId) sel.value = String(state.captureTargetId);
  else if (state.profiles.length) { sel.value = String(state.profiles[0].id); state.captureTargetId = state.profiles[0].id; }
}

function updateLevelUI(db, noise, mode) {
  const pct = Math.max(0, Math.min(100, (db + 80) * 1.25));
  const bar = $('#meterLevel');
  if (bar) bar.style.width = pct + '%';
  const txt = $('#levelDb');
  if (txt) txt.textContent = isFinite(db) ? `${db.toFixed(1)} dB` : '-∞ dB';

  if (mode === 'learn-manual') {
    const mInfo = $('#manualInfo');
    if (mInfo && isFinite(db) && isFinite(noise)) {
      const th = (noise + 10).toFixed(0);
      mInfo.textContent = `Ses: ${db.toFixed(0)} dB | Eşik: ${th} dB`;
    }
  }
}

function updateCaptureUI(m) {
  const ind = $('#caughtIndicator');
  ind.classList.toggle('caught', m.caught);
  ind.classList.toggle('not-caught', !m.caught);
  ind.textContent = m.caught ? 'YAKALANIYOR' : 'YAKALANMIYOR';
  const matchBar = $('#meterMatch');
  if (matchBar) matchBar.style.width = Math.round(m.score * 100) + '%';
  const ms = $('#matchScore');
  if (ms) ms.textContent = Math.round(m.score * 100) + '%';
}

async function startCapture() {
  if (!state.captureTargetId) { alert('Önce 1. Tanıt sekmesinden bir kişi tanıtın.'); return; }
  const profile = state.profiles.find((p) => String(p.id) === String(state.captureTargetId));
  if (!profile) { alert('Hedef profil bulunamadı.'); return; }
  if (!profile.mfccMean) { alert('Profil bozuk, yeniden tanıtın.'); return; }
  try {
    await startMic();
    worker.postMessage({ type: 'reset' });
    worker.postMessage({
      type: 'setMode',
      mode: 'capture',
      sensitivity: state.sensitivity,
      profile: {
        mfccMean: profile.mfccMean,
        mfccStd: profile.mfccStd,
        mfccMeanNorm: profile.mfccMeanNorm,
        f0Mean: profile.f0Mean,
      },
    });
    captureMode = true;
    sessionStart = Date.now();
    recordedCount = 0;
    $('#recCount').textContent = '0';
    $('#capturePanel').classList.remove('hidden');
    $('#btnCaptureStart').disabled = true;
    sessionTimerHandle = setInterval(() => {
      const dt = (Date.now() - sessionStart) / 1000;
      $('#sessionTimer').textContent = fmtTime(dt);
    }, 1000);
  } catch (err) {
    alert(err.message);
  }
}

async function stopCapture() {
  captureMode = false;
  clearInterval(sessionTimerHandle);
  worker?.postMessage({ type: 'setMode', mode: 'idle' });
  await stopMic();
  $('#capturePanel').classList.add('hidden');
  $('#btnCaptureStart').disabled = false;
  switchTab('dinle');
  refreshRecordingsUI();
}

async function onRecording(m) {
  const profile = state.profiles.find((p) => String(p.id) === String(state.captureTargetId));
  const rec = {
    personId: profile ? profile.id : null,
    personName: profile ? profile.name : '?',
    createdAt: m.caughtAt,
    duration: m.duration,
    levelDb: m.levelDb,
    wav: m.wavBuffer,
  };
  const id = await dbAdd(STORE_RECORDINGS, rec);
  rec.id = id;
  state.recordings.push(rec);
  recordedCount++;
  $('#recCount').textContent = String(recordedCount);
}

// ---------- 3. DİNLE ----------
function refreshRecordingsUI() {
  const chips = $('#filterChips');
  chips.innerHTML = '';
  const allChip = document.createElement('div');
  allChip.className = 'chip' + (state.filterPersonId == null ? ' active' : '');
  allChip.textContent = 'Tümü';
  allChip.onclick = () => { state.filterPersonId = null; refreshRecordingsUI(); };
  chips.appendChild(allChip);
  for (const p of state.profiles) {
    const c = document.createElement('div');
    c.className = 'chip' + (state.filterPersonId === p.id ? ' active' : '');
    c.textContent = p.name;
    c.onclick = () => { state.filterPersonId = p.id; refreshRecordingsUI(); };
    chips.appendChild(c);
  }

  const list = $('#recordList');
  list.innerHTML = '';
  let recs = state.recordings.slice().sort((a, b) => b.createdAt - a.createdAt);
  if (state.filterPersonId != null) recs = recs.filter((r) => r.personId === state.filterPersonId);
  if (!recs.length) {
    list.innerHTML = '<p class="muted" style="padding:12px">Bu filtre için kayıt yok.</p>';
    return;
  }
  for (const r of recs) {
    const card = document.createElement('div');
    card.className = 'rec-card';
    card.dataset.id = r.id;
    const blob = new Blob([r.wav], { type: 'audio/wav' });
    const url = URL.createObjectURL(blob);
    const tr = state.transcripts.find((t) => t.recordingId === r.id);
    card.innerHTML = `
      <div class="rec-header">
        <span class="who">${escapeHtml(r.personName)}</span>
        <span class="when">${fmtDate(r.createdAt)}</span>
      </div>
      <div class="rec-meta">
        <span>⏱ ${r.duration.toFixed(1)} sn</span>
        <span>🔊 ${r.levelDb.toFixed(0)} dB</span>
      </div>
      <audio controls src="${url}" preload="metadata"></audio>
      <div class="rec-actions">
        <button data-act="download">⬇ İndir</button>
        <button data-act="transcribe">📝 ${tr ? 'Tekrar Yazıya Dök' : 'Yazıya Dök'}</button>
        <button data-act="copy" ${tr ? '' : 'disabled'}>📋 Kopyala</button>
        <button data-act="delete" class="danger">🗑 Sil</button>
      </div>
      ${tr ? `<div class="rec-transcript"><span class="meta">${escapeHtml(tr.language)} · ${fmtDate(tr.createdAt)}</span>${escapeHtml(tr.text)}</div>` : ''}
    `;
    card.dataset.url = url;

    card.querySelector('[data-act=download]').onclick = () => {
      const a = document.createElement('a');
      a.href = url; a.download = `ses-${r.id}-${r.personName}.wav`;
      document.body.appendChild(a); a.click(); a.remove();
    };
    card.querySelector('[data-act=transcribe]').onclick = () => transcribeRecording(r, card);
    card.querySelector('[data-act=copy]').onclick = () => {
      const t = state.transcripts.find((t) => t.recordingId === r.id);
      if (t) navigator.clipboard.writeText(t.text).catch(() => {});
    };
    card.querySelector('[data-act=delete]').onclick = () => confirmDeleteRecording(r, card);
    list.appendChild(card);
  }
}

function confirmDeleteRecording(r, card) {
  const btn = card.querySelector('[data-act=delete]');
  if (btn.dataset.confirm !== '1') {
    btn.dataset.confirm = '1';
    btn.textContent = 'Emin misin?';
    setTimeout(() => { if (btn.isConnected) { btn.dataset.confirm = '0'; btn.textContent = '🗑 Sil'; } }, 3000);
    return;
  }
  doDeleteRecording(r);
}

async function doDeleteRecording(r) {
  await dbDelete(STORE_RECORDINGS, r.id);
  state.recordings = state.recordings.filter((x) => x.id !== r.id);
  const trs = state.transcripts.filter((t) => t.recordingId === r.id);
  for (const t of trs) await dbDelete(STORE_TRANSCRIPTS, t.id);
  state.transcripts = state.transcripts.filter((t) => t.recordingId !== r.id);
  refreshRecordingsUI();
}

// ---------- Transkripsiyon ----------
let whisperPipeline = null;
let whisperModelId = null;

async function getWhisperPipeline(modelId) {
  if (whisperPipeline && whisperModelId === modelId) return whisperPipeline;
  const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
  env.allowLocalModels = false;
  env.useBrowserCache = true;
  showStatus('Model yükleniyor: ' + modelId + ' …');
  whisperPipeline = await pipeline('automatic-speech-recognition', `Xenova/${modelId}`, {
    quantized: true,
    progress_callback: (p) => {
      if (p.status === 'progress' && p.file) {
        showStatus(`İndiriliyor: ${p.file} (${Math.round(p.progress || 0)}%)`);
      }
    },
  });
  whisperModelId = modelId;
  return whisperPipeline;
}

async function wavToFloat32(arrayBuffer, targetRate = 16000) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  await ctx.close();
  const chCount = audioBuf.numberOfChannels;
  const len = audioBuf.length;
  const mono = new Float32Array(len);
  for (let c = 0; c < chCount; c++) {
    const ch = audioBuf.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += ch[i] / chCount;
  }
  let mean = 0;
  for (let i = 0; i < mono.length; i++) mean += mono[i];
  mean /= mono.length;
  for (let i = 0; i < mono.length; i++) mono[i] -= mean;
  if (audioBuf.sampleRate === targetRate) return mono;
  return resampleLinear(mono, audioBuf.sampleRate, targetRate);
}

function resampleLinear(input, inRate, outRate) {
  const ratio = inRate / outRate;
  const outLen = Math.floor(input.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const f = pos - i0;
    out[i] = input[i0] * (1 - f) + input[i1] * f;
  }
  return out;
}

async function transcribeRecording(r, card) {
  try {
    showStatus('Hazırlanıyor…');
    const samples = await wavToFloat32(r.wav, 16000);

    let text = '';
    if (state.engine === 'cloud') {
      text = await transcribeCloud(r.wav, state.language);
    } else {
      const modelId = state.engine;
      const pipe = await getWhisperPipeline(modelId);
      showStatus('Yazıya dökülüyor…');
      const langMap = { turkish: 'turkish', english: 'english', german: 'german', french: 'french', spanish: 'spanish' };
      const result = await pipe(samples, {
        language: langMap[state.language] || 'turkish',
        task: 'transcribe',
        temperature: 0,
        no_repeat_ngram_size: 3,
        chunk_length_s: 30,
        stride_length_s: 5,
      });
      text = (result.text || '').trim();
    }

    const existing = state.transcripts.find((t) => t.recordingId === r.id);
    if (existing) {
      existing.text = text;
      existing.language = state.language;
      existing.createdAt = Date.now();
      await dbPut(STORE_TRANSCRIPTS, existing);
    } else {
      const t = { recordingId: r.id, text, language: state.language, createdAt: Date.now() };
      const id = await dbAdd(STORE_TRANSCRIPTS, t);
      t.id = id;
      state.transcripts.push(t);
    }
    showStatus('Tamamlandı.', 'ok');
    refreshRecordingsUI();
  } catch (err) {
    console.error(err);
    showStatus('Hata: ' + err.message, 'err');
  }
}

async function transcribeCloud(wavBuffer, lang) {
  if (!state.apiKey) throw new Error('API anahtarı girilmedi.');
  const blob = new Blob([wavBuffer], { type: 'audio/wav' });
  const form = new FormData();
  form.append('file', blob, 'audio.wav');
  form.append('model', state.apiModel);
  form.append('language', lang);
  form.append('prompt', `Bu ses ${lang} dilindedir. Yalnızca ${lang} dilinde yazıya dök.`);
  const resp = await fetch(state.apiEndpoint, {
    method: 'POST',
    headers: { Authorization: `Bearer ${state.apiKey}` },
    body: form,
  });
  if (!resp.ok) {
    const err = await resp.text();
    throw new Error(`Bulut AI hatası (${resp.status}): ${err.slice(0, 200)}`);
  }
  const data = await resp.json();
  return (data.text || '').trim();
}

async function transcribeAll() {
  let recs = state.recordings.slice().sort((a, b) => b.createdAt - a.createdAt);
  if (state.filterPersonId != null) recs = recs.filter((r) => r.personId === state.filterPersonId);
  if (!recs.length) { showStatus('Yazıya dökülecek kayıt yok.', 'err'); return; }
  showStatus(`Toplam ${recs.length} kayıt işlenecek…`);
  for (let i = 0; i < recs.length; i++) {
    showStatus(`(${i + 1}/${recs.length}) İşleniyor…`);
    try {
      const card = document.querySelector(`.rec-card[data-id="${recs[i].id}"]`);
      await transcribeRecording(recs[i], card);
    } catch (err) {
      console.error('Kayıt atlandı:', err);
    }
  }
  showStatus('Tüm kayıtlar işlendi.', 'ok');
}

// ---------- Dosya yükleme ----------
async function handleUpload(file) {
  try {
    showStatus('Ses dosyası işleniyor…');
    const ab = await file.arrayBuffer();
    const samples = await wavToFloat32(ab, 16000);
    const wav = encodeWavMono(samples, 16000);
    const rec = {
      personId: null,
      personName: 'Yüklenen',
      createdAt: Date.now(),
      duration: samples.length / 16000,
      levelDb: estimateLevel(samples),
      wav,
    };
    const id = await dbAdd(STORE_RECORDINGS, rec);
    rec.id = id;
    state.recordings.push(rec);
    refreshRecordingsUI();
    showStatus('Yüklendi.', 'ok');
  } catch (err) {
    showStatus('Yükleme hatası: ' + err.message, 'err');
  }
}

function estimateLevel(samples) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) if (Math.abs(samples[i]) > peak) peak = Math.abs(samples[i]);
  return 20 * Math.log10(peak + 1e-9);
}

function encodeWavMono(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + samples.length * 2, true); w(8, 'WAVE');
  w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return buf;
}

// ---------- Olay bağlamaları ----------
function bindEvents() {
  $$('.tabbar button').forEach((b) => {
    b.onclick = () => switchTab(b.dataset.tab);
  });

  $('#btnAutoLearn').onclick = startAutoLearn;
  $('#btnManualLearn').onclick = startManualLearn;
  $('#learnReset').onclick = resetLearning;
  $('#learnCancel').onclick = async () => { await stopLearning(); await stopMic(); };
  $('#manualReset').onclick = resetLearning;
  $('#manualCancel').onclick = async () => { await stopLearning(); await stopMic(); };

  const hold = $('#manualHold');
  const setManual = (v) => {
    hold.classList.toggle('pressed', v);
    worker?.postMessage({ type: 'setManualActive', active: v });
  };
  hold.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    try { hold.setPointerCapture(e.pointerId); } catch {}
    setManual(true);
  });
  hold.addEventListener('pointerup', (e) => { e.preventDefault(); setManual(false); });
  hold.addEventListener('pointercancel', () => setManual(false));

  $('#captureTarget').onchange = (e) => { state.captureTargetId = e.target.value; };
  $('#sensitivitySeg').onclick = (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    $$('#sensitivitySeg button').forEach((b) => b.classList.toggle('active', b === btn));
    state.sensitivity = btn.dataset.value;
  };
  $('#btnCaptureStart').onclick = startCapture;
  $('#btnCaptureStop').onclick = stopCapture;

  $('#langSelect').value = state.language;
  $('#langSelect').onchange = (e) => {
    state.language = e.target.value;
    localStorage.setItem('sesizi.lang', state.language);
  };
  $('#engineSelect').value = state.engine;
  $('#engineSelect').onchange = (e) => {
    state.engine = e.target.value;
    localStorage.setItem('sesizi.engine', state.engine);
    $('#cloudPanel').classList.toggle('hidden', state.engine !== 'cloud');
  };
  $('#cloudPanel').classList.toggle('hidden', state.engine !== 'cloud');
  $('#apiKeyInput').value = state.apiKey;
  $('#apiKeyInput').oninput = (e) => {
    state.apiKey = e.target.value.trim();
    localStorage.setItem('sesizi.apiKey', state.apiKey);
  };
  $('#apiEndpointInput').value = state.apiEndpoint;
  $('#apiEndpointInput').oninput = (e) => {
    state.apiEndpoint = e.target.value.trim();
    localStorage.setItem('sesizi.apiEndpoint', state.apiEndpoint);
  };
  $('#apiModelInput').value = state.apiModel;
  $('#apiModelInput').oninput = (e) => {
    state.apiModel = e.target.value.trim();
    localStorage.setItem('sesizi.apiModel', state.apiModel);
  };
  $('#btnTranscribeAll').onclick = transcribeAll;
  $('#btnUploadAudio').onclick = () => $('#fileInput').click();
  $('#fileInput').onchange = (e) => {
    const f = e.target.files[0];
    if (f) handleUpload(f);
    e.target.value = '';
  };
}

// ---------- Başlatma ----------
async function init() {
  if ('serviceWorker' in navigator) {
    try { await navigator.serviceWorker.register('./sw.js'); } catch (e) { console.warn('SW kaydı:', e); }
  }

  const consented = localStorage.getItem('sesizi.consent') === '1';
  if (!consented) {
    $('#consent').classList.remove('hidden');
    $('#consentCheck').onchange = (e) => { $('#consentAccept').disabled = !e.target.checked; };
    $('#consentAccept').onclick = async () => {
      localStorage.setItem('sesizi.consent', '1');
      $('#consent').classList.add('hidden');
      $('#app').classList.remove('hidden');
      await loadData();
    };
    return;
  }
  $('#consent').classList.add('hidden');
  $('#app').classList.remove('hidden');
  await loadData();
}

async function loadData() {
  state.profiles = await dbGetAll(STORE_PROFILES);
  state.recordings = await dbGetAll(STORE_RECORDINGS);
  state.transcripts = await dbGetAll(STORE_TRANSCRIPTS);
  bindEvents();
  renderProfileList();
  refreshCaptureTargets();
  refreshRecordingsUI();
  switchTab('tanit');
}

init();

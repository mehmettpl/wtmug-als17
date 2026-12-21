/* DSP Worker: 16 kHz yeniden örnekleme, VAD, MFCC, F0, profil eşleştirme,
   histerezis, ön-tampon (pre-roll) ve kayıt birleştirme. */

const CFG = {
  outRate: 16000,
  frameLen: 400,          // 25 ms @ 16 kHz
  hopLen: 160,            // 10 ms @ 16 kHz
  preRollFrames: 140,     // 1.4 s
  learnTargetSec: 5,      // hedef öğrenme süresi
  hangoverFrames: 50,     // 500 ms
  enterTh: 0.72,          // histerezis üst eşik
  exitTh: 0.55,           // histerezis alt eşik
  smoothAlpha: 0.3,
  numMel: 24,
  numMfcc: 12,
  fftSize: 512,
};

let inRate = 48000;
let ratio = inRate / CFG.outRate;
let resamplePos = 0, resampleLast = 0;

let sampleQ16 = new Float32Array(0);     // 16 kHz örnek kuyruğu
let frameBuf = new Float32Array(CFG.frameLen);

// VAD
let noiseFloor = 1e-4;
let noiseInit = false;

// Mod
let mode = 'idle';                       // idle | learn-auto | learn-manual | capture
let manualActive = false;
let sensitivity = 'normal';
let activeProfile = null;

// Öğrenme
let learnFrames = [];                    // {mfcc, f0, energy}
let learnSpeechSec = 0;

// Yakalama
let caught = false;
let smoothScore = 0;
let hangover = 0;

// Ön-tampon (hop boyutlu bloklar hâlinde)
const preRollBlocks = [];
let preRollBytes = 0;

// Aktif kayıt
let recBlocks = [];
let recStart = 0;
let recActive = false;

// ---- MFCC / mel filtreleri (bir kez) ----
const melFilters = buildMelFilters(CFG.numMel, CFG.fftSize, CFG.outRate, 0, CFG.outRate / 2);
const hamming = buildHamming(CFG.frameLen);
const dctTable = buildDCT(CFG.numMel, CFG.numMfcc);

// ---- Yardımcılar ----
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

// Radix-2 FFT (in-place)
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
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

// ---- Durumlu yeniden örnekleme ----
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

// ---- 16 kHz akış tamponu ----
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
  // hop kadar ilerlet
  qBuf.copyWithin(0, CFG.hopLen, qLen);
  qLen -= CFG.hopLen;
  return frame;
}

// ---- Özellik çıkarımı ----
function computeFeatures(frame) {
  // Enerji
  let energy = 0;
  for (let i = 0; i < frame.length; i++) energy += frame[i] * frame[i];
  energy /= frame.length;
  const db = 10 * Math.log10(energy + 1e-12);

  // Ön-vurgulama (0.97)
  const pre = new Float32Array(frame.length);
  pre[0] = frame[0];
  for (let i = 1; i < frame.length; i++) pre[i] = frame[i] - 0.97 * frame[i - 1];

  // Pencere
  const win = new Float32Array(frame.length);
  for (let i = 0; i < frame.length; i++) win[i] = pre[i] * hamming[i];

  // FFT
  const re = new Float32Array(CFG.fftSize);
  const im = new Float32Array(CFG.fftSize);
  re.set(win);
  fft(re, im);
  const mag = new Float32Array(CFG.fftSize / 2 + 1);
  for (let k = 0; k < mag.length; k++) mag[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);

  // Mel filtreleri
  const melE = new Float32Array(CFG.numMel);
  for (let m = 0; m < CFG.numMel; m++) {
    let s = 0;
    const f = melFilters[m];
    for (let k = 0; k < mag.length; k++) s += mag[k] * mag[k] * f[k];
    melE[m] = Math.log(s + 1e-10);
  }

  // DCT → MFCC
  const mfcc = new Float32Array(CFG.numMfcc);
  for (let k = 0; k < CFG.numMfcc; k++) {
    let s = 0;
    const off = k * CFG.numMel;
    for (let n = 0; n < CFG.numMel; n++) s += melE[n] * dctTable[off + n];
    mfcc[k] = s;
  }

  // F0 (autocorrelation) — kaba tahmin
  let f0 = 0;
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
    if (bestVal > 0.3 && bestLag > 0) f0 = CFG.outRate / bestLag;
  }

  return { mfcc, f0, energy, db };
}

// ---- VAD (uyarlanabilir gürültü tabanı) ----
function updateVad(db) {
  // Gürültü tabanı yavaş yükselir, hızlı düşer
  const linNoise = Math.pow(10, noiseFloor / 10);
  const linCur = Math.pow(10, db / 10);
  if (!noiseInit) { noiseFloor = db; noiseInit = true; }
  if (db < noiseFloor) noiseFloor = noiseFloor * 0.95 + db * 0.05;
  else noiseFloor = noiseFloor * 0.999 + db * 0.001;
  const threshold = noiseFloor + (sensitivity === 'far' ? 6 : 10);
  return db > threshold;
}

// ---- Profil eşleştirme ----
function matchScore(feat, profile) {
  if (!profile) return 0;
  // MFCC cosine (std ile normalize) + F0 yakınlığı
  let dot = 0, nA = 0, nB = 0;
  for (let i = 0; i < CFG.numMfcc; i++) {
    const z = (feat.mfcc[i] - profile.mfccMean[i]) / (profile.mfccStd[i] + 1e-6);
    dot += z * profile.mfccMeanNorm[i];
    nA += z * z; nB += profile.mfccMeanNorm[i] * profile.mfccMeanNorm[i];
  }
  const cos = dot / (Math.sqrt(nA * nB) + 1e-9);
  // -1..1 → 0..1
  let s = (cos + 1) / 2;
  // F0 yakınlığı
  if (feat.f0 > 0 && profile.f0Mean > 0) {
    const d = Math.abs(feat.f0 - profile.f0Mean) / (profile.f0Mean + 1e-6);
    s *= Math.max(0, 1 - d * 0.8);
  }
  return Math.max(0, Math.min(1, s));
}

// ---- Kayıt başlat / bitir ----
function startRecording() {
  recBlocks = preRollBlocks.slice(); // ön-tamponu ekle
  recStart = Date.now();
  recActive = true;
}

function finalizeRecording() {
  if (!recActive) return;
  recActive = false;
  if (recBlocks.length === 0) return;

  // Toplam uzunluk
  let total = 0;
  for (const b of recBlocks) total += b.length;
  const pcm = new Float32Array(total);
  let o = 0;
  for (const b of recBlocks) { pcm.set(b, o); o += b.length; }

  // DC offset temizleme + soft limit
  let mean = 0;
  for (let i = 0; i < pcm.length; i++) mean += pcm[i];
  mean /= pcm.length;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) { pcm[i] -= mean; if (Math.abs(pcm[i]) > peak) peak = Math.abs(pcm[i]); }
  const gain = peak > 0 ? Math.min(0.95 / peak, 8) : 1; // aşırı yükseltmeyi sınırla
  for (let i = 0; i < pcm.length; i++) pcm[i] = Math.tanh(pcm[i] * gain * 1.05);

  // WAV
  const wav = encodeWav(pcm, CFG.outRate);
  const dur = pcm.length / CFG.outRate;
  const levelDb = 20 * Math.log10(peak + 1e-9);

  self.postMessage({
    type: 'recording',
    wavBuffer: wav.buffer,
    duration: dur,
    levelDb,
    caughtAt: recStart,
  }, [wav.buffer]);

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

// ---- Öğrenme tamamlama ----
function checkLearnDone() {
  const targetSec = CFG.learnTargetSec;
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

  // Normalize edilmiş ortalama (cosine için)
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

// ---- Ana çerçeve işleme ----
function processFrame(frame) {
  const feat = computeFeatures(frame);
  const speech = updateVad(feat.db);

  // Seviye göstergesi
  self.postMessage({ type: 'level', db: feat.db });

  if (mode === 'learn-auto' || (mode === 'learn-manual' && manualActive)) {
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

    // Histerezis
    const wasCaught = caught;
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

    // Ön-tampon güncelle
    preRollBlocks.push(frame.slice());
    preRollBytes += frame.length;
    while (preRollBlocks.length > CFG.preRollFrames) {
      preRollBytes -= preRollBlocks[0].length;
      preRollBlocks.shift();
    }

    if (recActive) recBlocks.push(frame.slice());

    self.postMessage({
      type: 'decision',
      caught,
      score: smoothScore,
      db: feat.db,
    });
  }
}

// ---- Mesaj protokolü ----
self.onmessage = (e) => {
  const m = e.data;
  switch (m.type) {
    case 'init':
      inRate = m.sampleRate;
      ratio = inRate / CFG.outRate;
      resamplePos = 0; resampleLast = 0;
      qBuf = new Float32Array(0); qLen = 0;
      self.postMessage({ type: 'ready' });
      break;

    case 'setMode':
      mode = m.mode;
      sensitivity = m.sensitivity || 'normal';
      if (m.profile) activeProfile = m.profile;
      if (mode === 'capture') {
        // Yakalama modunda öğrenme durumunu sıfırla
        learnFrames = []; learnSpeechSec = 0;
        caught = false; smoothScore = 0; hangover = 0;
        preRollBlocks.length = 0; recActive = false;
      }
      if (mode === 'idle') {
        // temizle
        preRollBlocks.length = 0; recActive = false; caught = false;
      }
      break;

    case 'setManualActive':
      manualActive = !!m.active;
      break;

    case 'reset':
      learnFrames = []; learnSpeechSec = 0;
      preRollBlocks.length = 0; recActive = false;
      caught = false; smoothScore = 0; hangover = 0;
      break;

    case 'processChunk': {
      // Ham (inRate) örnekleri
      const input = new Float32Array(m.samples);
      const res = resampleChunk(input);
      pushSamples(res);
      // İşlenebildiği kadar çerçeve işle
      for (;;) {
        const frame = pullFrame();
        if (!frame) break;
        processFrame(frame);
      }
      break;
    }
  }
};
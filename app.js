/* Ses İzi — Ana uygulama
   - IndexedDB (profiles, recordings, transcripts)
   - Mikrofon akışı (ham ayarlar + AudioWorklet)
   - DSP Worker yönetimi
   - 3 sekmeli arayüz
   - Whisper (transformers.js) ve Bulut AI transkripsiyon
*/

// ---------- Sabitler ----------
const DB_NAME = 'ses-izi';
const DB_VERSION = 1;
const STORE_PROFILES = 'profiles';
const STORE_RECORDINGS = 'recordings';
const STORE_TRANSCRIPTS = 'transcripts';

// ---------- IndexedDB ----------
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

// ---------- Mikrofon + AudioWorklet + Worker ----------
let audioCtx = null;
let mediaStream = null;
let workletNode = null;
let sourceNode = null;
let worker = null;
let wakeLock = null;

async function acquireWakeLock() {
  try {
    if ('wakeLock' in navigator) {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    }
  } catch (e) { /* sessizce geç */ }
}
async function releaseWakeLock() {
  try { if (wakeLock) { await wakeLock.release(); wakeLock = null; } } catch {}
}

async function startMic() {
  if (!window.isSecureContext) {
    throw new Error('Mikrofon erişimi için HTTPS gerekli. Uygulamayı HTTPS üzerinden açın.');
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Tarayıcınız mikrofon erişimini desteklemiyor.');
  }

  // Ham ayarlar — tarayıcı ses filtreleri KAPALI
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

  // Worklet'i yükle
  await audioCtx.audioWorklet.addModule('./worklets/capture-processor.js');

  // Worker'ı oluştur (henüz yoksa)
  if (!worker) {
    worker = new Worker('./workers/dsp-worker.js', { type: 'module' });
    worker.onmessage = onWorkerMessage;
    worker.postMessage({ type: 'init', sampleRate: audioCtx.sampleRate });
  } else {
    worker.postMessage({ type: 'init', sampleRate: audioCtx.sampleRate });
  }

  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioCtx, 'capture-processor');
  workletNode.port.onmessage = (e) => {
    // Örnekleri worker'a aktar
    const samples = e.data;
    worker.postMessage({ type: 'processChunk', samples: samples.buffer }, [samples.buffer]);
  };

  sourceNode.connect(workletNode);
  // workletNode'u destination'a BAĞLAMAYIN → sıfır hoparlör çıkışı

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

// Worker mesajları
let learnMode = null;   // 'auto' | 'manual'
let captureMode = false;
let sessionStart = 0;
let sessionTimerHandle = null;
let recordedCount = 0;

function onWorkerMessage(e) {
  const m = e.data;
  switch (m.type) {
    case 'level':
      updateLevelUI(m.db);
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
  const mInfo = $('#manualInfo');
  if (mInfo) mInfo.textContent = `${sec.toFixed(1)} sn`;
}

async function onLearnComplete(profile) {
  // Profil adı: sıradaki numara
  const nextIdx = state.profiles.length + 1;
  const name = `${nextIdx}. kişi`;
  profile.name = name;
  const id = await dbAdd(STORE_PROFILES, profile);
  profile.id = id;
  state.profiles.push(profile);
  renderProfileList();

  // Öğrenme modundan çık
  await stopLearning();
  await stopMic();

  // 2. Yakala sekmesine geç
  switchTab('yakala');
  refreshCaptureTargets();
  // Otomatik hedef seç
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
    if (e.key === 'Enter') { input.blur(); }
    if (e.key === 'Escape') { finish(false); }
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

function updateLevelUI(db) {
  const pct = Math.max(0, Math.min(100, (db + 80) * 1.25)); // -80..0 dB → 0..100
  const bar = $('#meterLevel');
  if (bar) bar.style.width = pct + '%';
  const txt = $('#levelDb');
  if (txt) txt.textContent = isFinite(db) ? `${db.toFixed(1)} dB` : '-∞ dB';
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
  // 3. Dinle sekmesine geç
  switchTab('dinle');
  refreshRecordingsUI();
}

async function onRecording(m) {
  // WAV'ı kaydet
  const profile = state.profiles.find((p) => String(p.id) === String(state.captureTargetId));
  const rec = {
    personId: profile ? profile.id : null,
    personName: profile ? profile.name : '?',
    createdAt: m.caughtAt,
    duration: m.duration,
    levelDb: m.levelDb,
    wav: m.wavBuffer, // ArrayBuffer
  };
  const id = await dbAdd(STORE_RECORDINGS, rec);
  rec.id = id;
  state.recordings.push(rec);
  recordedCount++;
  $('#recCount').textContent = String(recordedCount);
}

// ---------- 3. DİNLE ----------
function refreshRecordingsUI() {
  // Kişi filtresi çipleri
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

  // Kayıt kartları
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
    // URL'yi kart kapanınca serbest bırak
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

// WAV → Float32Array (16 kHz mono)
async function wavToFloat32(arrayBuffer, targetRate = 16000) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  await ctx.close();
  // Mono'ya indir
  const chCount = audioBuf.numberOfChannels;
  const len = audioBuf.length;
  const mono = new Float32Array(len);
  for (let c = 0; c < chCount; c++) {
    const ch = audioBuf.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += ch[i] / chCount;
  }
  // DC temizle
  let mean = 0;
  for (let i = 0; i < mono.length; i++) mean += mono[i];
  mean /= mono.length;
  for (let i = 0; i < mono.length; i++) mono[i] -= mean;
  // Yeniden örnekle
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
      const modelId = state.engine; // whisper-base | whisper-tiny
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

    // Transkripti kaydet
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

// ---------- Dosya yükleme (test için) ----------
async function handleUpload(file) {
  try {
    showStatus('Ses dosyası işleniyor…');
    const ab = await file.arrayBuffer();
    const samples = await wavToFloat32(ab, 16000);
    // WAV'a çevir (16 kHz mono)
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
  // Sekmeler
  $$('.tabbar button').forEach((b) => {
    b.onclick = () => switchTab(b.dataset.tab);
  });

  // 1. Tanıt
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
  hold.addEventListener('pointerdown', (e) => { e.preventDefault(); setManual(true); });
  hold.addEventListener('pointerup', (e) => { e.preventDefault(); setManual(false); });
  hold.addEventListener('pointercancel', () => setManual(false));
  hold.addEventListener('pointerleave', () => setManual(false));

  // 2. Yakala
  $('#captureTarget').onchange = (e) => { state.captureTargetId = e.target.value; };
  $('#sensitivitySeg').onclick = (e) => {
    const btn = e.target.closest('button');
    if (!btn) return;
    $$('#sensitivitySeg button').forEach((b) => b.classList.toggle('active', b === btn));
    state.sensitivity = btn.dataset.value;
  };
  $('#btnCaptureStart').onclick = startCapture;
  $('#btnCaptureStop').onclick = stopCapture;

  // 3. Dinle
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
  // Service Worker
  if ('serviceWorker' in navigator) {
    try { await navigator.serviceWorker.register('./sw.js'); } catch (e) { console.warn('SW kaydı:', e); }
  }

  // Rıza kontrolü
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

// PWA kurulum ipucu
window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); window.__installPrompt = e; });

init();
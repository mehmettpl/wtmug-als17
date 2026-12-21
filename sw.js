const CACHE = 'ses-izi-v2';
const APP_SHELL = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './manifest.json',
  './worklets/capture-processor.js',
  './workers/dsp-worker.js',
];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await Promise.allSettled(APP_SHELL.map((u) => cache.add(u).catch(() => null)));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)));
    self.clients.claim();
  })());
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;

  // Transformers.js / CDN / model dosyaları: cache-first, arka planda güncelle
  const url = new URL(req.url);
  const isCDN = url.hostname.includes('jsdelivr') || url.hostname.includes('huggingface')
             || url.hostname.includes('cdn-lfs') || url.hostname.includes('unpkg');

  if (isCDN) {
    e.respondWith((async () => {
      const cache = await caches.open(CACHE + '-cdn');
      const cached = await cache.match(req);
      const fetchPromise = fetch(req).then((res) => {
        if (res && res.ok) cache.put(req, res.clone());
        return res;
      }).catch(() => cached);
      return cached || fetchPromise;
    })());
    return;
  }

  // Uygulama kabuğu: cache-first + network fallback
  e.respondWith((async () => {
    const cached = await caches.match(req, { ignoreSearch: true });
    if (cached) return cached;
    try {
      const res = await fetch(req);
      if (res && res.ok) {
        const cache = await caches.open(CACHE);
        cache.put(req, res.clone());
      }
      return res;
    } catch {
      if (req.mode === 'navigate') return caches.match('./index.html');
      return new Response('', { status: 504 });
    }
  })());
});
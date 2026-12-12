// Telefon tarafı: sensörü okur, 200 ms'de bir paket halinde Mac'e yollar. Model burada çalışmaz.
const k = new URLSearchParams(location.search).get("k") || "";
const el = (id) => document.getElementById(id);
const ETIKETLER = ["ayakta", "oturma", "uzanma", "yürüme", "merdiven çıkma", "merdiven inme"];

let ws = null, kuyruk = [], nullSayisi = 0, gonderilen = 0, sonT = [], kilit = null;
let aktifEtiket = null, kayitAcik = false, kayitBaslangic = 0, calisiyor = false;

// Aşama 0 ile aynı satır biçimi: [t_ms, ax, ay, az (m/s²), alpha, beta, gamma (derece/s)]
function satir(e) {
  const a = e.accelerationIncludingGravity, w = e.rotationRate;
  if (!a || !w) return null;
  const r = [e.timeStamp, a.x, a.y, a.z, w.alpha, w.beta, w.gamma];
  return r.some((v) => v == null || !Number.isFinite(v)) ? null : r;
}

function hareket(e) {
  const r = satir(e);
  if (r === null) { nullSayisi++; return; }
  kuyruk.push(r);
  sonT.push(r[0]);
  if (sonT.length > 120) sonT.shift();
  if (kuyruk.length > 3000) kuyruk.splice(0, kuyruk.length - 3000); // bağlantı koparsa bellek şişmesin
}

function olculenHz() {
  if (sonT.length < 3) return 0;
  const d = sonT.slice(1).map((t, i) => t - sonT[i]).sort((a, b) => a - b);
  return 1000 / d[Math.floor(d.length / 2)];
}

function gonder(m) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m));
}

function baglan() {
  ws = new WebSocket(`wss://${location.host}/ws/telefon?k=${encodeURIComponent(k)}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.tip !== "tahmin") return;
    el("tahmin").textContent = m.durum === "bosluk" ? "veri boşluğu" : m.sinif_tr;
    el("kalib").textContent = m.kalibre ? "kalibre edildi" : "kalibrasyon için birkaç adım yürü";
  };
  ws.onclose = () => { if (calisiyor) setTimeout(baglan, 1000); };
}

setInterval(() => {
  if (!calisiyor) return;
  if (ws && ws.readyState === WebSocket.OPEN && kuyruk.length) {
    const paket = kuyruk.splice(0, kuyruk.length);
    gonder({ tip: "veri", satirlar: paket, null: nullSayisi });
    gonderilen += paket.length;
  }
  const bagli = ws && ws.readyState === WebSocket.OPEN;
  el("durum").textContent = `${bagli ? "Bağlı" : "Bağlantı yok, yeniden deneniyor"} · ${olculenHz().toFixed(1)} Hz · ` +
    `gönderilen ${gonderilen} · eksik ${nullSayisi}${kilit ? " · ekran açık tutuluyor" : ""}`;
  if (kayitAcik) {
    const s = Math.round((Date.now() - kayitBaslangic) / 1000);
    el("kayitDurum").innerHTML = `<span class="kayit-acik">KAYIT AÇIK</span> · ${el("oturum").value} · ${s} sn · etiket: ${aktifEtiket || "yok"}`;
  }
}, 200);

el("basla").onclick = async () => {
  try {
    if (typeof DeviceMotionEvent === "undefined") throw new Error("Bu tarayıcıda hareket sensörü yok");
    if (typeof DeviceMotionEvent.requestPermission === "function") {
      const c = await DeviceMotionEvent.requestPermission();
      if (c !== "granted") throw new Error("İzin verilmedi: " + c);
    }
    try { kilit = await navigator.wakeLock?.request("screen"); } catch (_) { kilit = null; }
    window.addEventListener("devicemotion", hareket);
    calisiyor = true;
    baglan();
    el("basla").disabled = true;
    el("basla").textContent = "Çalışıyor";
  } catch (e) {
    el("durum").textContent = "Hata: " + e.message;
  }
};

for (const ad of ETIKETLER) {
  const b = document.createElement("button");
  b.textContent = ad;
  b.onclick = () => {
    aktifEtiket = aktifEtiket === ad ? null : ad;
    document.querySelectorAll("#etiketler button").forEach((x) => x.classList.toggle("secili", x.textContent === aktifEtiket));
    gonder({ tip: "etiket", etiket: aktifEtiket });
  };
  el("etiketler").appendChild(b);
}

el("kayit").onclick = () => {
  kayitAcik = !kayitAcik;
  gonder({ tip: "kayit", acik: kayitAcik, oturum: el("oturum").value });
  el("kayit").textContent = kayitAcik ? "Kaydı durdur" : "Kaydı başlat";
  el("oturum").disabled = kayitAcik;
  kayitBaslangic = Date.now();
  if (!kayitAcik) el("kayitDurum").textContent = "Kayıt durduruldu, dosya Mac'e yazıldı";
};

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState === "visible" && calisiyor && !kilit) {
    try { kilit = await navigator.wakeLock?.request("screen"); } catch (_) {}
  }
});

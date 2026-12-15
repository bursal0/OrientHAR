// Telefon tarafı: sensörü okur, 200 ms'de bir paket halinde Mac'e yollar. Model burada çalışmaz.
const k = new URLSearchParams(location.search).get("k") || "";
const el = (id) => document.getElementById(id);
const ETIKETLER = ["ayakta", "oturma", "uzanma", "yürüme", "merdiven çıkma", "merdiven inme"];
const RENK_SIRA = ["yürüme", "merdiven çıkma", "merdiven inme", "oturma", "ayakta", "uzanma"];
const renk = (ad) => { const i = RENK_SIRA.indexOf(ad); return i < 0 ? "var(--soluk)" : `var(--c${i})`; };
const azHareket = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SERIT_UZUNLUK = 24;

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

function yaz(e, metin) { if (e.textContent !== metin) e.textContent = metin; }
function yazHtml(e, html) { if (e.innerHTML !== html) e.innerHTML = html; }

// ---- tahmin yazısı: eskisi yukarı kayıp kaybolur, yenisi aşağıdan gelir ----
let tahminHedef = null, tahminZaman = null;
function tahminYaz(metin, bos) {
  const t = el("tahmin");
  t.classList.toggle("bos", bos);
  if (metin === tahminHedef) return;
  tahminHedef = metin;
  if (azHareket || t.textContent === "–") { t.textContent = metin; return; }
  clearTimeout(tahminZaman);
  t.classList.remove("giris"); t.classList.add("cikis");
  tahminZaman = setTimeout(() => {
    t.textContent = tahminHedef;
    t.classList.remove("cikis"); void t.offsetWidth; t.classList.add("giris");
  }, 190);
}

function seritEkle(ad) {
  const i = document.createElement("i");
  if (ad) i.style.setProperty("--renk", renk(ad)); else i.className = "atlandi";
  el("serit").appendChild(i);
  while (el("serit").children.length > SERIT_UZUNLUK) el("serit").firstChild.remove();
}

function baglan() {
  ws = new WebSocket(`wss://${location.host}/ws/telefon?k=${encodeURIComponent(k)}`);
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.tip !== "tahmin") return;
    const bosluk = m.durum === "bosluk";
    tahminYaz(bosluk ? "veri boşluğu" : m.sinif_tr, bosluk);
    el("tahminKart").style.setProperty("--aktif", bosluk ? "var(--soluk)" : renk(m.sinif_tr));
    seritEkle(bosluk ? null : m.sinif_tr);
    yaz(el("kalib"), m.kalibre ? "Yön kalibre edildi" : "Kalibrasyon için birkaç adım yürü");
    el("kalib").classList.toggle("tamam", !!m.kalibre);
  };
  ws.onclose = () => { if (calisiyor) setTimeout(baglan, 1000); };
}

function sure(ms) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

setInterval(() => {
  if (!calisiyor) return;
  if (ws && ws.readyState === WebSocket.OPEN && kuyruk.length) {
    const paket = kuyruk.splice(0, kuyruk.length);
    gonder({ tip: "veri", satirlar: paket, null: nullSayisi });
    gonderilen += paket.length;
  }
  const bagli = ws && ws.readyState === WebSocket.OPEN;
  yaz(el("baglanti"), bagli ? "Mac'e bağlı" : "bağlanıyor…");
  el("baglanti").className = "rozet " + (bagli ? "ok" : "uyari");
  const hz = olculenHz();
  yazHtml(el("hz"), `${hz.toFixed(0)}<small>Hz</small>`);
  el("hz").className = "d num" + (hz && hz < 40 ? " kotu" : "");
  yaz(el("gonderilen"), gonderilen.toLocaleString("tr-TR"));
  yaz(el("eksik"), String(nullSayisi));
  yaz(el("durum"), bagli ? `Sensör çalışıyor${kilit ? " · ekran açık tutuluyor" : ""}` : "Bağlantı yok, yeniden deneniyor");
  if (kayitAcik) {
    yaz(el("kayitSayac"), sure(Date.now() - kayitBaslangic));
    yazHtml(el("kayitDurum"), `oturum <b>${el("oturum").value}</b> · etiket: <b>${aktifEtiket || "yok"}</b>`);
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
    el("basla").querySelector("span").textContent = "Çalışıyor";
    el("istat").hidden = false;
    el("durum").classList.remove("hata");
  } catch (e) {
    el("durum").textContent = "Hata: " + e.message;
    el("durum").classList.add("hata");
  }
};

for (const ad of ETIKETLER) {
  const b = document.createElement("button");
  b.className = "etiket-dugme"; b.dataset.ad = ad; b.textContent = ad;
  b.style.setProperty("--renk", renk(ad));
  b.onclick = () => {
    aktifEtiket = aktifEtiket === ad ? null : ad;
    document.querySelectorAll("#etiketler button").forEach((x) => x.classList.toggle("secili", x.dataset.ad === aktifEtiket));
    gonder({ tip: "etiket", etiket: aktifEtiket });
  };
  el("etiketler").appendChild(b);
}

el("kayit").onclick = () => {
  if (!kayitAcik && !(ws && ws.readyState === WebSocket.OPEN)) {
    yaz(el("kayitDurum"), "Önce Başlat'a bas: sunucuya bağlı değil");
    return;
  }
  kayitAcik = !kayitAcik;
  gonder({ tip: "kayit", acik: kayitAcik, oturum: el("oturum").value });
  el("kayit").textContent = kayitAcik ? "Kaydı durdur" : "Kaydı başlat";
  el("kayit").classList.toggle("acik", kayitAcik);
  el("kayitPanel").classList.toggle("acik", kayitAcik);
  el("oturum").disabled = kayitAcik;
  kayitBaslangic = Date.now();
  if (kayitAcik) {
    yaz(el("kayitSayac"), "0:00");
    yazHtml(el("kayitDurum"), `oturum <b>${el("oturum").value}</b> · etiket: <b>${aktifEtiket || "yok"}</b>`);
  }
  else yaz(el("kayitDurum"), "Kayıt durduruldu, dosya Mac'e yazıldı");
};

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState === "visible" && calisiyor && !kilit) {
    try { kilit = await navigator.wakeLock?.request("screen"); } catch (_) {}
  }
});

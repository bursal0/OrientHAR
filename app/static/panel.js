// Mac paneli: sunucudan 4 kez/sn durum alır; etiket, kayıt ve kalibrasyon komutlarını gönderir.
const k = new URLSearchParams(location.search).get("k") || "";
const el = (id) => document.getElementById(id);
const ETIKETLER = ["ayakta", "oturma", "uzanma", "yürüme", "merdiven çıkma", "merdiven inme"];
const css = (ad) => getComputedStyle(document.documentElement).getPropertyValue(ad).trim();
let ws = null, son = null;

function gonder(m) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m)); }

function baglan() {
  ws = new WebSocket(`wss://${location.host}/ws/panel?k=${encodeURIComponent(k)}`);
  ws.onmessage = (ev) => { son = JSON.parse(ev.data); ciz(son); };
  ws.onclose = () => { el("baglanti").textContent = "sunucu yok"; el("baglanti").className = "rozet uyari"; setTimeout(baglan, 1000); };
}

function cizgi(canvas, veri, kanallar, aralik) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.clearRect(0, 0, w, h);
  const [alt, ust] = aralik, y = (v) => h - 6 - ((v - alt) / (ust - alt)) * (h - 12);
  c.strokeStyle = css("--izgara"); c.lineWidth = 1;
  c.fillStyle = css("--ikincil"); c.font = "11px system-ui";
  for (const v of [alt, (alt + ust) / 2, ust]) {
    c.beginPath(); c.moveTo(34, y(v)); c.lineTo(w, y(v)); c.stroke();
    c.fillText(v.toFixed(1), 0, y(v) + 4);
  }
  if (!veri) return;
  const stiller = [[css("--x"), []], [css("--y"), [6, 4]], [css("--z"), [2, 3]]];
  kanallar.forEach((kanal, i) => {
    c.strokeStyle = stiller[i][0]; c.setLineDash(stiller[i][1]); c.lineWidth = 2; c.beginPath();
    veri.forEach((satir, j) => {
      const x = 34 + (j / (veri.length - 1)) * (w - 34), v = Math.max(alt, Math.min(ust, satir[kanal]));
      j ? c.lineTo(x, y(v)) : c.moveTo(x, y(v));
    });
    c.stroke();
  });
  c.setLineDash([]);
}

function ciz(d) {
  const oynatma = d.mod === "oynatma";
  el("mod").textContent = oynatma ? `OYNATMA: ${d.oynatma_dosya}` : "CANLI";
  el("mod").className = "rozet " + (oynatma ? "uyari" : "ok");
  el("baglanti").textContent = d.baglanti ? "veri geliyor" : "bağlantı yok";
  el("baglanti").className = "rozet " + (d.baglanti ? "ok" : "uyari");

  el("hz").textContent = `örnekleme: ${d.hz} Hz${d.hz && d.hz < 40 ? " (düşük!)" : ""}`;
  el("paket").textContent = d.son_paket_ms == null ? "henüz paket yok" : `son paket: ${d.son_paket_ms} ms önce`;
  el("eksik").textContent = `eksik ölçüm: ${d.null}`;

  const t = d.tahmin;
  const tazeTahmin = d.baglanti && t && t.durum === "tahmin";
  if (!t) {
    el("aktivite").textContent = d.baglanti ? "veri toplanıyor (2,56 sn)" : "–";
  } else if (t.durum === "bosluk") {
    el("aktivite").textContent = "veri boşluğu, pencere atlandı";
  } else {
    el("aktivite").textContent = t.sinif_tr;
  }
  el("aktivite").className = tazeTahmin ? "" : "eski";
  if (t && !d.baglanti) el("aktivite").textContent += " (eski)";
  el("yumusak").textContent = t && t.durum === "tahmin" ? `son 3 pencere: ${t.yumusak_sinif_tr}` : "";
  el("gercek").textContent = d.gercek_etiket ? `kayıttaki gerçek etiket: ${d.gercek_etiket}` : "";

  const p = t && t.olasilik ? t.olasilik : d.siniflar_tr.map(() => 0);
  el("barlar").innerHTML = d.siniflar_tr.map((ad, i) =>
    `<div class="bar"><span>${ad}</span><div class="iz"><div class="dolu" style="width:${(100 * p[i]).toFixed(1)}%"></div></div><span>${(100 * p[i]).toFixed(0)}%</span></div>`).join("");

  el("ms").textContent = t && t.model_ms != null ? `model süresi: ${t.model_ms} ms (3 model topluluğu)` : "";
  el("ortivme").textContent = t && t.ortalama_ivme ? `ortalama ivme (g): x ${t.ortalama_ivme[0].toFixed(2)}, y ${t.ortalama_ivme[1].toFixed(2)}, z ${t.ortalama_ivme[2].toFixed(2)}` : "";
  cizgi(el("ivme"), t && t.sinyal, [0, 1, 2], [-2, 2]);
  cizgi(el("jiro"), t && t.sinyal, [3, 4, 5], [-4, 4]);

  el("kalibDurum").textContent = !d.kalibrasyon_acik ? "kapalı (ham yön kullanılıyor)"
    : d.kalibre ? `aktif: son ${d.kalibrasyon_pencere} yürüme penceresinden` : "bekliyor: birkaç adım yürü";
  el("kalibAc").textContent = d.kalibrasyon_acik ? "Kalibrasyon açık" : "Kalibrasyon kapalı";
  el("kalibAc").classList.toggle("secili", d.kalibrasyon_acik);

  const kd = d.kayit;
  document.querySelectorAll("#etiketler button").forEach((b) => b.classList.toggle("secili", b.textContent === kd.etiket));
  el("kayit").textContent = kd.acik ? "Kaydı durdur" : "Kaydı başlat";
  el("oturum").disabled = kd.acik;
  el("kayitDurum").textContent = kd.acik ? `KAYIT AÇIK · oturum ${kd.oturum} · ${kd.sure_sn} sn · ${kd.satir} satır · etiket: ${kd.etiket || "yok"}`
    : kd.dosya ? `son dosya: ${kd.dosya}` : "kayıt kapalı";
}

for (const ad of ETIKETLER) {
  const b = document.createElement("button");
  b.textContent = ad;
  b.onclick = () => gonder({ tip: "etiket", etiket: son && son.kayit.etiket === ad ? null : ad });
  el("etiketler").appendChild(b);
}
el("kayit").onclick = () => gonder({ tip: "kayit", acik: !(son && son.kayit.acik), oturum: el("oturum").value });
el("kalibAc").onclick = () => gonder({ tip: "kalibrasyon", islem: son && son.kalibrasyon_acik ? "kapat" : "ac" });
el("kalibSifirla").onclick = () => gonder({ tip: "kalibrasyon", islem: "sifirla" });
window.addEventListener("resize", () => son && ciz(son));
baglan();

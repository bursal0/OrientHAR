// Mac paneli: sunucudan 4 kez/sn durum alır; etiket, kayıt ve kalibrasyon komutlarını gönderir.
// Görsel katman: değişen değerler requestAnimationFrame ile yumuşak geçişle çizilir; sunucu mesaj biçimi aynı.
const k = new URLSearchParams(location.search).get("k") || "";
const el = (id) => document.getElementById(id);
const ETIKETLER = ["ayakta", "oturma", "uzanma", "yürüme", "merdiven çıkma", "merdiven inme"];
const RENK_SIRA = ["yürüme", "merdiven çıkma", "merdiven inme", "oturma", "ayakta", "uzanma"];
const renk = (ad) => { const i = RENK_SIRA.indexOf(ad); return i < 0 ? "var(--soluk)" : `var(--c${i})`; };
const css = (ad) => getComputedStyle(document.documentElement).getPropertyValue(ad).trim();
const GECMIS_UZUNLUK = 48, KALIB_HAFIZA = 10, CEVRE = 2 * Math.PI * 52;
const azHareket = matchMedia("(prefers-reduced-motion: reduce)").matches;
let ws = null, son = null;

function gonder(m) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m)); }

function baglan() {
  ws = new WebSocket(`wss://${location.host}/ws/panel?k=${encodeURIComponent(k)}`);
  ws.onmessage = (ev) => { son = JSON.parse(ev.data); ciz(son); };
  ws.onclose = () => { rozet(el("baglanti"), "sunucu yok", "hata"); setTimeout(baglan, 1000); };
}

function rozet(e, yazi, tur, nabiz = false) {
  if (e.textContent !== yazi) e.textContent = yazi;
  e.className = `rozet ${tur}${nabiz ? " nabiz" : ""}`;
}
function yaz(e, metin) { if (e.textContent !== metin) e.textContent = metin; }
function yazHtml(e, html) { if (e.innerHTML !== html) e.innerHTML = html; }

// ---- yumuşak sayı geçişi ------------------------------------------------------------------
const tweenler = new Map();
function sayiGecis(e, hedef, bicim) {
  const t = tweenler.get(e) || { deger: hedef, hedef };
  t.hedef = hedef; t.bicim = bicim; tweenler.set(e, t);
  if (azHareket) t.deger = hedef;
  dongu();
}

// ---- aktivite yazısı: eskisi yukarı kayıp kaybolur, yenisi aşağıdan gelir ------------------
let aktiviteHedef = null, aktiviteZaman = null;
function aktiviteYaz(metin, eski) {
  const a = el("aktivite");
  a.classList.toggle("eski", eski);
  if (metin === aktiviteHedef) return;
  aktiviteHedef = metin;
  if (azHareket || a.textContent === "–") { a.textContent = metin; return; }
  clearTimeout(aktiviteZaman);
  a.classList.remove("giris"); a.classList.add("cikis");
  aktiviteZaman = setTimeout(() => {
    a.textContent = aktiviteHedef;
    a.classList.remove("cikis"); void a.offsetWidth; a.classList.add("giris");
  }, 210);
}

// ---- olasılık çubukları: bir kez kurulur, sonra yalnızca ölçek değişir ---------------------
let barSiniflar = "";
function barlariKur(siniflar) {
  const anahtar = siniflar.join("|");
  if (anahtar === barSiniflar) return;
  barSiniflar = anahtar;
  el("barlar").innerHTML = siniflar.map((ad) =>
    `<div class="bar" style="--renk:${renk(ad)}"><span class="ad">${ad}</span><div class="iz"><div class="dolu"></div></div><span class="deger num">0%</span></div>`).join("");
  el("lejantRenk").innerHTML = siniflar.map((ad) => `<span style="--renk:${renk(ad)}">${ad}</span>`).join("");
}
function barlariGuncelle(p) {
  const enIyi = p.indexOf(Math.max(...p));
  el("barlar").querySelectorAll(".bar").forEach((b, i) => {
    b.querySelector(".dolu").style.transform = `scaleX(${p[i]})`;
    b.classList.toggle("lider", p[enIyi] > 0 && i === enIyi);
    sayiGecis(b.querySelector(".deger"), 100 * p[i], (v) => `${v.toFixed(0)}%`);
  });
}

// ---- tahmin geçmişi şeridi ----------------------------------------------------------------
let sonPencere = null, gercekGoruldu = false;
function seritEkle(serit, ad, sinif) {
  const i = document.createElement("i");
  if (sinif) i.className = sinif;
  if (ad) { i.style.setProperty("--renk", renk(ad)); i.title = ad; }
  serit.appendChild(i);
  while (serit.children.length > GECMIS_UZUNLUK) serit.firstChild.remove();
}
function gecmisGuncelle(d) {
  const t = d.tahmin;
  if (!t || t.t_bitis === sonPencere) return;
  sonPencere = t.t_bitis;
  const tahmin = t.durum === "tahmin";
  seritEkle(el("seritModel"), tahmin ? t.sinif_tr : null, tahmin ? "" : "atlandi");
  if (d.gercek_etiket) gercekGoruldu = true;
  seritEkle(el("seritGercek"), d.gercek_etiket, d.gercek_etiket ? "" : "bos");
  el("seritGercekSatir").hidden = !gercekGoruldu;
  const n = el("seritModel").children.length;
  yaz(el("gecmisBilgi"), `son ${n} pencere · ≈${Math.round(n * 1.28)} sn`);
}

// ---- sinyal grafikleri: yeni pencereye 350 ms'lik geçişle akar -----------------------------
const grafikler = {
  ivme: { kanallar: [0, 1, 2], aralik: [-2, 2], eski: null, yeni: null, bas: 0 },
  jiro: { kanallar: [3, 4, 5], aralik: [-4, 4], eski: null, yeni: null, bas: 0 },
};
const GECIS_MS = 350;
const yumusat = (x) => 1 - Math.pow(1 - x, 3);

function grafikVeri(ad, sinyal) {
  const g = grafikler[ad];
  if (sinyal === g.kaynak) return;
  g.kaynak = sinyal;
  const yeni = sinyal ? g.kanallar.map((c) => sinyal.map((r) => r[c])) : null;
  g.eski = g.yeni && yeni && g.yeni[0].length === yeni[0].length ? anlik(g, performance.now()) : yeni;
  g.yeni = yeni; g.bas = performance.now();
  dongu();
}
function anlik(g, simdi) {
  if (!g.yeni) return null;
  if (!g.eski || azHareket) return g.yeni;
  const a = yumusat(Math.min(1, Math.max(0, (simdi - g.bas) / GECIS_MS)));
  return g.yeni.map((kanal, i) => kanal.map((v, j) => g.eski[i][j] + (v - g.eski[i][j]) * a));
}

let renkler = null;
function renkleriOku() {
  renkler = { izgara: css("--izgara"), soluk: css("--soluk"), ikincil: css("--ikincil"),
              cizgi: [css("--x"), css("--y"), css("--z")] };
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renkleriOku(); hepsiniCiz(); });

function grafikCiz(canvas, g, simdi) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  const [alt, ust] = g.aralik, sol = 30, y = (v) => h - 8 - ((v - alt) / (ust - alt)) * (h - 16);
  c.font = "12px ui-sans-serif,system-ui"; c.textBaseline = "middle"; c.textAlign = "right";
  for (const v of [alt, alt / 2, 0, ust / 2, ust]) {
    c.strokeStyle = renkler.izgara; c.lineWidth = v === 0 ? 1.5 : 1;
    c.setLineDash(v === 0 ? [] : [3, 4]);
    c.beginPath(); c.moveTo(sol, Math.round(y(v)) + 0.5); c.lineTo(w, Math.round(y(v)) + 0.5); c.stroke();
    if (v !== alt / 2 && v !== ust / 2) { c.fillStyle = renkler.soluk; c.fillText(v.toFixed(0), sol - 8, y(v)); }
  }
  c.setLineDash([]);
  const veri = anlik(g, simdi);
  if (!veri) {
    c.textAlign = "center"; c.fillStyle = renkler.soluk; c.fillText("pencere bekleniyor", (w + sol) / 2, h / 2);
    return;
  }
  const desen = [[], [6, 4], [2, 3]];
  veri.forEach((kanal, i) => {
    c.strokeStyle = renkler.cizgi[i]; c.setLineDash(desen[i]);
    c.lineWidth = 2; c.lineJoin = "round"; c.lineCap = "round"; c.beginPath();
    kanal.forEach((v, j) => {
      const x = sol + 4 + (j / (kanal.length - 1)) * (w - sol - 4), yy = y(Math.max(alt, Math.min(ust, v)));
      j ? c.lineTo(x, yy) : c.moveTo(x, yy);
    });
    c.stroke();
  });
  c.setLineDash([]);
}

// ---- tek animasyon döngüsü: iş yoksa durur -----------------------------------------------
let rafId = null;
function dongu() { if (rafId === null) rafId = requestAnimationFrame(kare); }
function kare() {
  rafId = null;
  const simdi = performance.now(); // rAF zaman damgası mesaj anından eski olabilir
  let devam = false;
  for (const [e, t] of tweenler) {
    const fark = t.hedef - t.deger;
    t.deger = Math.abs(fark) < 0.05 ? t.hedef : t.deger + fark * 0.18;
    yaz(e, t.bicim(t.deger));
    if (t.deger !== t.hedef) devam = true;
  }
  for (const ad in grafikler) {
    grafikCiz(el(ad), grafikler[ad], simdi);
    if (grafikler[ad].eski && simdi - grafikler[ad].bas < GECIS_MS) devam = true;
  }
  if (devam) dongu();
}
function hepsiniCiz() { dongu(); }

// ---- ana çizim ---------------------------------------------------------------------------
function ciz(d) {
  const oynatma = d.mod === "oynatma";
  rozet(el("mod"), oynatma ? `OYNATMA · ${d.oynatma_dosya}` : "CANLI", oynatma ? "uyari" : "ok");
  rozet(el("baglanti"), d.baglanti ? "veri geliyor" : "bağlantı yok", d.baglanti ? "ok" : "uyari", d.baglanti);

  // istatistikler
  const hzKotu = d.hz && d.hz < 40;
  yazHtml(el("hz"), `${d.hz}<small>Hz${hzKotu ? " düşük" : ""}</small>`);
  el("hz").className = "d num" + (hzKotu ? " kotu" : "");
  yazHtml(el("paket"), d.son_paket_ms == null ? "–" : `${d.son_paket_ms}<small>ms</small>`);
  el("paket").className = "d num" + (d.son_paket_ms > 1500 ? " kotu" : d.son_paket_ms > 500 ? " orta" : "");
  yaz(el("eksik"), String(d.null));

  const t = d.tahmin;
  const tahmin = t && t.durum === "tahmin";
  const tazeTahmin = d.baglanti && tahmin;

  // ana tahmin
  let metin;
  if (!t) metin = d.baglanti ? "veri toplanıyor…" : "–";
  else if (t.durum === "bosluk") metin = "veri boşluğu";
  else metin = t.sinif_tr + (d.baglanti ? "" : " (eski)");
  aktiviteYaz(metin, !tazeTahmin);
  el("tahminKart").classList.toggle("soluk-mod", !!t && !d.baglanti);
  el("tahminKart").style.setProperty("--aktif", tahmin ? renk(t.sinif_tr) : "var(--soluk)");

  const p = t && t.olasilik ? t.olasilik : d.siniflar_tr.map(() => 0);
  const guven = tahmin ? Math.max(...p) : 0;
  el("yay").style.strokeDasharray = CEVRE;
  el("yay").style.strokeDashoffset = CEVRE * (1 - guven);
  if (tahmin) sayiGecis(el("guven"), 100 * guven, (v) => `${v.toFixed(0)}%`);
  if (!tahmin) { tweenler.delete(el("guven")); yaz(el("guven"), "–"); }

  yazHtml(el("yumusak"), tahmin ? `son 3 pencere: <b>${t.yumusak_sinif_tr}</b>` : "");
  const gercek = el("gercek");
  if (d.gercek_etiket) {
    const dogru = tahmin && t.sinif_tr === d.gercek_etiket;
    yazHtml(gercek, `${tahmin ? (dogru ? "✓" : "✗") : ""} gerçek: <b>${d.gercek_etiket}</b>`);
    gercek.className = "cip" + (tahmin ? (dogru ? " dogru" : " yanlis") : "");
  } else { yaz(gercek, ""); gercek.className = "cip"; }

  barlariKur(d.siniflar_tr);
  barlariGuncelle(p);
  gecmisGuncelle(d);

  yazHtml(el("ms"), t && t.model_ms != null ? `${t.model_ms.toFixed(1)}<small>ms</small>` : "–");
  const o = t && t.ortalama_ivme;
  yazHtml(el("ortivme"), o ? `<span>ortalama ivme (g)</span><span>x <b>${o[0].toFixed(2)}</b></span><span>y <b>${o[1].toFixed(2)}</b></span><span>z <b>${o[2].toFixed(2)}</b></span>` : "");

  grafikVeri("ivme", t && t.sinyal);
  grafikVeri("jiro", t && t.sinyal);

  // kalibrasyon
  const kp = d.kalibrasyon_pencere || 0;
  yaz(el("kalibDurum"), !d.kalibrasyon_acik ? "Kapalı: ham yön kullanılıyor"
    : d.kalibre ? `Aktif: son ${kp} yürüme penceresinden` : "Bekliyor: birkaç adım yürü");
  yaz(el("kalibYazi"), d.kalibrasyon_acik ? "Açık" : "Kapalı");
  el("kalibAc").classList.toggle("secili", d.kalibrasyon_acik);
  el("kalibAc").setAttribute("aria-pressed", String(d.kalibrasyon_acik));
  el("kalibIlerleme").querySelectorAll("i").forEach((n, i) => n.classList.toggle("dolu", d.kalibrasyon_acik && i < kp));

  // kayıt
  const kd = d.kayit;
  document.querySelectorAll("#etiketler button").forEach((b) => b.classList.toggle("secili", b.dataset.ad === kd.etiket));
  yaz(el("kayit"), kd.acik ? "Kaydı durdur" : "Kaydı başlat");
  el("kayit").classList.toggle("acik", kd.acik);
  el("oturum").disabled = kd.acik;
  el("kayitPanel").classList.toggle("acik", kd.acik);
  const sn = kd.acik ? Math.floor(kd.sure_sn) : 0;
  yaz(el("kayitSayac"), `${Math.floor(sn / 60)}:${String(sn % 60).padStart(2, "0")}`);
  yazHtml(el("kayitDurum"), kd.acik ? `oturum <b>${kd.oturum}</b> · ${kd.satir} satır · etiket: <b>${kd.etiket || "yok"}</b>`
    : kd.dosya ? `son dosya: ${kd.dosya}` : "kayıt kapalı");
}

// ---- kurulum -----------------------------------------------------------------------------
for (let i = 0; i < KALIB_HAFIZA; i++) el("kalibIlerleme").appendChild(document.createElement("i"));
ETIKETLER.forEach((ad, i) => {
  const b = document.createElement("button");
  b.className = "etiket-dugme"; b.dataset.ad = ad; b.style.setProperty("--renk", renk(ad));
  b.innerHTML = `${ad}<kbd>${i + 1}</kbd>`;
  b.onclick = () => gonder({ tip: "etiket", etiket: son && son.kayit.etiket === ad ? null : ad });
  el("etiketler").appendChild(b);
});
const kayitDegistir = () => gonder({ tip: "kayit", acik: !(son && son.kayit.acik), oturum: el("oturum").value });
el("kayit").onclick = kayitDegistir;
el("kalibAc").onclick = () => gonder({ tip: "kalibrasyon", islem: son && son.kalibrasyon_acik ? "kapat" : "ac" });
el("kalibSifirla").onclick = () => gonder({ tip: "kalibrasyon", islem: "sifirla" });

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  const n = Number(e.key);
  if (e.key >= "1" && e.key <= "6") el("etiketler").children[n - 1].click();
  else if (e.key === "0") gonder({ tip: "etiket", etiket: null });
  else if (e.key === "r" || e.key === "R") kayitDegistir();
});

renkleriOku();
window.addEventListener("resize", hepsiniCiz);
hepsiniCiz();
baglan();

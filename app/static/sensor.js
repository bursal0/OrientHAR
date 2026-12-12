// Aşama 0: iPhone'dan 6 kanal + zaman oku.
const rows = [];      // her eleman: [t, ax, ay, az, alpha, beta, gamma]
let nullCount = 0;    // eksik gelen ölçüm sayısı
const el = (id) => document.getElementById(id);

// iOS'ta sensör izni ister; izin sistemi olmayan tarayıcıda doğrudan devam eder.
async function askPermission() {
  if (typeof DeviceMotionEvent.requestPermission === "function") {
    return await DeviceMotionEvent.requestPermission();
  }
  return "granted";
}

// Bir sensör olayını [t, ax, ay, az, alpha, beta, gamma] satırına çevirir.
// Eksik değer varsa null döner: eksik veri 0 ile doldurulmaz.
function toRow(event) {
  const a = event.accelerationIncludingGravity;
  const w = event.rotationRate;
  if (!a || !w) return null;
  const row = [event.timeStamp, a.x, a.y, a.z, w.alpha, w.beta, w.gamma];
  return row.some((v) => v == null) ? null : row;
}

// Ölçümler arası sürenin medyanından gerçek örnekleme hızını (Hz) bulur.
function medianHz(rows) {
  if (rows.length < 2) return 0;
  const dts = [];
  for (let i = 1; i < rows.length; i++) dts.push(rows[i][0] - rows[i - 1][0]);
  dts.sort((x, y) => x - y);
  const mid = dts[Math.floor(dts.length / 2)];
  return mid > 0 ? 1000 / mid : 0;
}

function onMotion(event) {
  try {
    const row = toRow(event);
    if (row === null) nullCount++;
    else rows.push(row);
    if (rows.length % 10 === 0) render();
  } catch (e) { fail(e); }
}

function render() {
  const r = rows[rows.length - 1];
  if (!r) { el("live").textContent = `Geçerli ölçüm yok, eksik: ${nullCount}`; return; }
  const sec = (r[0] - rows[0][0]) / 1000;
  const f = (v) => v.toFixed(2).padStart(8);
  el("live").textContent =
    `ivme (m/s²)\n x${f(r[1])} y${f(r[2])} z${f(r[3])}\n` +
    `dönüş (derece/s)\n a${f(r[4])} b${f(r[5])} g${f(r[6])}\n\n` +
    `satır ${rows.length}  süre ${sec.toFixed(1)} sn\n` +
    `medyan ${medianHz(rows.slice(-250)).toFixed(1)} Hz  eksik ${nullCount}`;
}

function fail(e) {
  window.removeEventListener("devicemotion", onMotion);
  el("status").textContent = "Hata: " + e.message;
  el("start").disabled = false;
  el("stop").disabled = rows.length === 0;
}

el("start").onclick = async () => {
  try {
    if (typeof DeviceMotionEvent === "undefined") throw new Error("Bu tarayıcıda hareket sensörü yok");
    const answer = await askPermission();
    if (answer !== "granted") throw new Error("İzin verilmedi: " + answer);
    rows.length = 0; nullCount = 0;
    window.addEventListener("devicemotion", onMotion);
    el("status").textContent = "Kaydediyor, ekranı açık tut";
    el("start").disabled = true; el("stop").disabled = false;
  } catch (e) { fail(e); }
};

el("stop").onclick = async () => {
  window.removeEventListener("devicemotion", onMotion);
  try {
    render();
    const res = await fetch("/save", { method: "POST", body: JSON.stringify(rows) });
    const text = await res.text();
    if (!res.ok) throw new Error(text);
    el("status").textContent = `Kaydedildi: ${text}`;
    el("start").disabled = false; el("stop").disabled = true;
  } catch (e) { fail(e); }
};

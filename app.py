#!/usr/bin/env python3
"""
Web 2 mode YOLO — Deteksi Penyakit Daun Jagung.

Jalankan:
    python app.py
    # atau: python main.py app
    # lalu buka di browser: http://127.0.0.1:5000

Mode 1 — Kamera realtime YOLO:  /kamera   (video streaming, kotak YOLO live)
Mode 2 — Upload gambar:        /upload   (pilih file, hasil + kotak + klasifikasi Tahap 1)

PERINGATAN: bobot YOLO bawaan (yolov8n.pt) adalah model COCO, BUKAN model
penyakit jagung. Di foto daun, YOLO bawaan biasanya 0 kotak — itu normal.
Nama penyakit + confidence di halaman hasil berasal dari klasifikasi
Tahap 1 (ResNet50), bukan dari YOLO. Ganti config.yaml yolo.weights
dengan models/best.pt hasil training untuk deteksi penyakit yang benar.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_from_directory, url_for

from src.config import load_config
from src.yolo_modes import _peringatan_yolo, deteksi_frame, gen_frame_kamera, run_yolo_upload

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "data" / "upload"
HASIL_DIR = ROOT / "results" / "yolo"
ALLOWED = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # maks 10 MB per upload

CSS = """
body{font-family:system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 16px;color:#1a1a1a;line-height:1.5}
a{color:#0b6e3f}.card{border:1px solid #ddd;border-radius:12px;padding:20px;margin:16px 0}
h1{font-size:26px}h2{font-size:20px}.warn{background:#fff3cd;border:1px solid #e6c200;border-radius:8px;padding:12px}
.ok{background:#e6f4ea;border-radius:8px;padding:12px}img{max-width:100%;border-radius:8px}
button,input[type=file]{padding:10px 16px;font-size:16px}button{background:#0b6e3f;color:#fff;border:0;border-radius:8px;cursor:pointer}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}
"""

HOME = """
<h1>🌽 Deteksi Penyakit Daun Jagung</h1>
<p>2 mode YOLO. Pilih salah satu:</p>
<div class="card"><h2>Mode 1 — Kamera Realtime YOLO</h2>
<p>Kamera laptop jalan terus, kotak YOLO digambar live di video. Tiap kotak
diklasifikasi Tahap 1 (diulang tiap 1,5 detik pada kotak terbesar).</p>
<p><a href="/kamera"><button>Buka Kamera</button></a></p></div>
<div class="card"><h2>Mode 2 — Upload Gambar</h2>
<p>Pilih 1 foto daun dari laptop. Tiap kotak YOLO di-crop lalu diklasifikasi,
jadi tiap kotak punya nama penyakit + confidence sendiri.</p>
<p><a href="/upload"><button>Upload Gambar</button></a></p></div>
<div class="warn"><b>Penting:</b> {{ peringatan }}</div>
<p><a href="/">← Beranda</a> · Bobot YOLO saat ini: <code>{{ weights }}</code></p>
"""

UPLOAD_FORM = """
<h1>Mode 2 — Upload Gambar</h1>
<div class="warn"><b>Penting:</b> {{ peringatan }}</div>
<div class="card"><form method="post" enctype="multipart/form-data">
<p><input type="file" name="gambar" accept=".jpg,.jpeg,.png" required></p>
<p><button type="submit">Deteksi Gambar Ini</button></p>
<p>Satu daun per foto, latar polos, cahaya cukup. Maks 10 MB (JPG/PNG).</p>
</form></div>
<p><a href="/">← Beranda</a> · <a href="/kamera">Mode 1 Kamera →</a></p>
"""

HASIL = """
<h1>Hasil Mode 2 — Upload Gambar</h1>
<div class="warn"><b>Penting:</b> {{ peringatan }}</div>
<h2>Kotak klasifikasi: {{ jumlah }} kotak</h2>
<p>Tiap kotak YOLO di-crop lalu diklasifikasi Tahap 1, jadi label di tiap kotak
adalah nama penyakit + confidence dari crop kotak itu, bukan cuma label YOLO.</p>
<table><tr><th>#</th><th>Klasifikasi kotak</th><th>YOLO asal</th><th>Box (x1,y1,x2,y2)</th></tr>
{% for k in kotak %}<tr><td>{{ loop.index }}</td>
<td><b>{{ k.klasifikasi.nama_tampil if k.klasifikasi else 'Tidak yakin' }}</b>
{{ k.klasifikasi.confidence_pct ~ '%' if k.klasifikasi else '' }}
{% if k.klasifikasi and not k.klasifikasi.is_corn %}<br><small>Label model: {{ k.klasifikasi.label_en }}</small>{% endif %}
{% if k.sumber_kotak == 'fallback_seluruh_gambar' %}<br><small>(kotak fallback: seluruh gambar, YOLO 0 kotak)</small>{% endif %}</td>
<td>{{ k.label_yolo_id ~ ' ' ~ k.confidence_yolo_pct ~ '%' if k.label_yolo_id else '-' }}</td>
<td>{{ k.xyxy }}</td></tr>{% endfor %}</table>
<h2>Klasifikasi seluruh gambar (Tahap 1)</h2>
{% if klasifikasi %}
<div class="ok"><b>{{ klasifikasi.prediksi_utama.nama_id }}</b> — {{ klasifikasi.prediksi_utama.confidence_pct }}%<br>
Gejala: {{ klasifikasi.prediksi_utama.gejala }} · Waktu: {{ klasifikasi.prediksi_utama.waktu }}</div>
{% else %}<p>Klasifikasi Tahap 1 tidak tersedia.</p>{% endif %}
<h2>Gambar beranotasi</h2>
<img src="{{ url_for('hasil_file', nama=gambar_anotasi) }}" alt="Hasil YOLO">
<p><a href="/upload">← Upload gambar lain</a> · <a href="/">Beranda</a></p>
"""

KAMERA = """
<h1>Mode 1 — Kamera Realtime YOLO</h1>
<div class="warn"><b>Penting:</b> {{ peringatan }}</div>
<p>Klik <b>Nyalakan Kamera</b> — browser akan meminta izin akses kamera.
Setelah izin diberikan, pilih kamera yang mau dipakai (mis. kamera laptop,
bukan kamera virtual seperti Iriun), lalu arahkan ke daun jagung.
Kotak deteksi + label penyakit digambar langsung di atas video.</p>
<p>
<button id="btn-nyala" type="button">Nyalakan Kamera</button>
<button id="btn-mati" type="button" disabled>Matikan</button>
<select id="pilih-kamera" disabled></select>
</p>
<p id="status">Kamera belum dinyalakan.</p>
<div style="position:relative;max-width:100%">
<video id="video" autoplay playsinline muted style="width:100%;border-radius:8px;background:#000"></video>
<canvas id="overlay" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none"></canvas>
</div>
<p><a href="/">← Beranda</a> · <a href="/upload">Mode 2 Upload →</a></p>
<script>
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const statusEl = document.getElementById('status');
const btnNyala = document.getElementById('btn-nyala');
const btnMati = document.getElementById('btn-mati');
const pilih = document.getElementById('pilih-kamera');
let stream = null, timer = null, sibuk = false;

async function daftarKamera() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter(d => d.kind === 'videoinput');
  pilih.innerHTML = '';
  cams.forEach((c, i) => {
    const o = document.createElement('option');
    o.value = c.deviceId;
    o.textContent = c.label || ('Kamera ' + (i + 1));
    pilih.appendChild(o);
  });
  pilih.disabled = cams.length < 2;
  return cams;
}

async function nyalakan(deviceId) {
  matikanStream();
  statusEl.textContent = 'Meminta izin kamera… klik "Allow/Izinkan" di browser.';
  const constraints = { video: deviceId
    ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
    : { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false };
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (e) {
    statusEl.textContent = 'Akses kamera ditolak/tidak ada: ' + e.name +
      '. Klik ikon kamera di address bar browser untuk mengizinkan, lalu coba lagi.';
    return;
  }
  video.srcObject = stream;
  await video.play();
  const cams = await daftarKamera();
  const aktif = stream.getVideoTracks()[0].getSettings().deviceId;
  if (aktif) pilih.value = aktif;
  btnNyala.disabled = true; btnMati.disabled = false;
  statusEl.textContent = 'Kamera nyala. Mendeteksi… (frame pertama agak lama, model dimuat)';
  clearInterval(timer);
  timer = setInterval(kirimFrame, 800);
}

function matikanStream() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
}

function matikan() {
  clearInterval(timer); timer = null;
  matikanStream();
  video.srcObject = null;
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
  btnNyala.disabled = false; btnMati.disabled = true;
  statusEl.textContent = 'Kamera dimatikan.';
}

function gambarKotak(kotak) {
  const ctx = overlay.getContext('2d');
  overlay.width = video.clientWidth; overlay.height = video.clientHeight;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.lineWidth = 3; ctx.font = 'bold 16px system-ui, sans-serif';
  for (const k of kotak) {
    const x = k.x1 * overlay.width, y = k.y1 * overlay.height;
    const w = (k.x2 - k.x1) * overlay.width, h = (k.y2 - k.y1) * overlay.height;
    ctx.strokeStyle = k.warna; ctx.strokeRect(x, y, w, h);
    const teks = k.label + ' ' + k.confidence.toFixed(2);
    const tw = ctx.measureText(teks).width + 10;
    const ly = y - 24 < 0 ? y : y - 24;
    ctx.fillStyle = k.warna; ctx.fillRect(x, ly, Math.min(tw, overlay.width - x), 24);
    ctx.fillStyle = '#fff'; ctx.fillText(teks, x + 5, ly + 17);
  }
}

async function kirimFrame() {
  if (!stream || sibuk || video.videoWidth === 0) return;
  sibuk = true;
  try {
    const skala = Math.min(1, 640 / video.videoWidth);
    const c = document.createElement('canvas');
    c.width = Math.round(video.videoWidth * skala);
    c.height = Math.round(video.videoHeight * skala);
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
    const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', 0.8));
    const fd = new FormData(); fd.append('frame', blob, 'frame.jpg');
    const resp = await fetch('/api/frame', { method: 'POST', body: fd });
    if (!resp.ok) throw new Error('server ' + resp.status);
    const data = await resp.json();
    gambarKotak(data.kotak);
    statusEl.textContent = data.kotak.length
      ? 'Terdeteksi: ' + data.kotak.map(k => k.label + ' ' + k.confidence.toFixed(2)).join(', ')
      : 'Tidak ada kotak terdeteksi.';
  } catch (e) {
    statusEl.textContent = 'Deteksi gagal: ' + e.message;
  } finally { sibuk = false; }
}

btnNyala.addEventListener('click', () => nyalakan(pilih.value || undefined));
btnMati.addEventListener('click', matikan);
pilih.addEventListener('change', () => { if (stream) nyalakan(pilih.value); });
</script>
"""


def _konteks():
    cfg = load_config()
    w = cfg["yolo"]["weights"]
    return {"peringatan": _peringatan_yolo(w) or "Bobot YOLO adalah models/best.pt hasil training penyakit jagung.",
            "weights": w}


@app.route("/")
def beranda():
    return render_template_string(CSS.join(["<style>", "</style>"]) + HOME, **_konteks())


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template_string("<style>" + CSS + "</style>" + UPLOAD_FORM, **_konteks())
    f = request.files.get("gambar")
    if not f or not f.filename:
        return "Tidak ada file yang dipilih. <a href='/upload'>Kembali</a>", 400
    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED:
        return "Format harus JPG atau PNG. <a href='/upload'>Kembali</a>", 400
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    # Nama file aman: buang karakter aneh, simpan apa adanya di data/upload/
    nama = Path(f.filename).name
    path = UPLOAD_DIR / nama
    f.save(path)
    hasil = run_yolo_upload(str(path), dengan_klasifikasi=True)
    return render_template_string(
        "<style>" + CSS + "</style>" + HASIL,
        peringatan=hasil["peringatan_yolo"] or "Bobot YOLO adalah models/best.pt hasil training penyakit jagung.",
        klasifikasi=hasil["klasifikasi_tahap1"],
        jumlah=hasil["jumlah_kotak"],
        kotak=hasil["kotak"],
        gambar_anotasi=Path(hasil["gambar_beranotasi"]).name,
    )


@app.route("/hasil/<nama>")
def hasil_file(nama):
    return send_from_directory(HASIL_DIR, nama)


@app.route("/kamera")
def kamera():
    return render_template_string("<style>" + CSS + "</style>" + KAMERA, **_konteks())


@app.route("/api/frame", methods=["POST"])
def api_frame():
    """Terima 1 frame JPEG dari kamera browser, kembalikan kotak JSON.

    Kamera dibuka oleh browser (getUserMedia + izin user), bukan oleh
    server — jadi user bisa memilih kamera mana yang dipakai.
    """
    f = request.files.get("frame")
    if not f:
        return jsonify({"error": "tidak ada frame"}), 400
    from PIL import Image
    try:
        pil = Image.open(io.BytesIO(f.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "frame bukan gambar valid"}), 400
    try:
        return jsonify(deteksi_frame(pil))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/video_feed")
def video_feed():
    cfg = load_config()
    # Cek kamera dulu di sini, supaya kalau tidak ada kamera user dapat
    # pesan error yang jelas (500), bukan stream yang putus di tengah jalan.
    import cv2
    cam_idx = cfg["yolo"].get("camera_index", cfg["webcam"]["camera_index"])
    probe = cv2.VideoCapture(cam_idx)
    ada = probe.isOpened()
    probe.release()
    if not ada:
        return (f"Tidak bisa membuka kamera index {cam_idx}. "
                "Coba tutup aplikasi lain yang memakai kamera, atau "
                "jalankan: python main.py yolo-kamera --camera 1"), 500
    return Response(gen_frame_kamera(camera_index=cam_idx,
                                     weights=cfg["yolo"]["weights"]),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


def jalankan_app(host: str = "127.0.0.1", port: int = 5000):
    print("Web 2 mode YOLO jalan di:")
    print(f"  http://{host}:{port}/          (pilih mode)")
    print(f"  http://{host}:{port}/kamera   (Mode 1 - Kamera Realtime YOLO)")
    print(f"  http://{host}:{port}/upload   (Mode 2 - Upload Gambar)")
    print("Tekan Ctrl+C untuk berhenti.")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    jalankan_app()

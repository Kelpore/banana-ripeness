#!/usr/bin/env python3
"""Merekam video demo aplikasi (browser otomatis, Playwright).

Pakai (aplikasi harus berjalan di APP_URL):
    python3 demo/record_demo.py
Hasil: demo/demo_raw/<video>.webm  ->  diubah ke demo/banana_ripeness_demo.mp4 oleh ffmpeg.
"""
import glob
import os
import shutil
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
APP_URL = os.environ.get('APP_URL', 'http://localhost:7860')
RAW = os.path.join(HERE, 'demo_raw')
OUT = os.path.join(HERE, 'banana_ripeness_demo.mp4')

# (berkas contoh, keterangan di layar)
STEPS = [
    ('unripe_1.jpg', 'Foto pisang hijau, model memprediksi: MENTAH'),
    ('ripe_2.jpg', 'Foto pisang kuning: MATANG'),
    ('rotten_1.jpg', 'Pisang sangat gelap dan lunak: BUSUK'),
    ('unripe_2.jpg', 'Pisang hijau pada latar putih: MENTAH (keyakinan lebih rendah)'),
    ('ripe_1.jpg', 'Kasus gagal (foto dari luar dataset): pisang matang diprediksi BUSUK'),
    ('overripe_1.jpg', 'Kasus gagal: pisang terlalu matang diprediksi BUSUK, kelas overripe rentan'),
]

CAPTION_JS = """(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:0;right:0;bottom:0;padding:14px 20px;background:rgba(31,56,100,0.92);color:#fff;font:600 20px sans-serif;z-index:9999;text-align:center';
    document.body.appendChild(el);
  }
  el.textContent = text;
}"""


def main():
    if os.path.exists(RAW):
        shutil.rmtree(RAW)
    os.makedirs(RAW)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={'width': 1280, 'height': 720},
                                  record_video_dir=RAW, record_video_size={'width': 1280, 'height': 720})
        page = ctx.new_page()
        page.goto(APP_URL, wait_until='networkidle')
        page.evaluate(CAPTION_JS, 'Klasifikasi Kematangan Pisang dengan Deep Learning (MobileNetV2 fine-tuning)')
        page.wait_for_timeout(3000)
        for fname, caption in STEPS:
            page.evaluate(CAPTION_JS, caption)
            before = page.locator('text=Keyakinan').count()
            page.locator('input[type=file]').first.set_input_files(os.path.join(ROOT, 'samples', fname))
            page.wait_for_function(
                "() => document.body.innerText.includes('Keyakinan')", timeout=60000)
            page.wait_for_timeout(3500)
        page.evaluate(CAPTION_JS, 'Kode, bobot model, dan tes ada di repositori GitHub')
        page.wait_for_timeout(3000)
        ctx.close()
        browser.close()

    webm = glob.glob(os.path.join(RAW, '*.webm'))[0]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', webm,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '23',
                    '-movflags', '+faststart', OUT], check=True)
    print(f'wrote {OUT} ({os.path.getsize(OUT)/1024/1024:.2f} MB)')


if __name__ == '__main__':
    main()

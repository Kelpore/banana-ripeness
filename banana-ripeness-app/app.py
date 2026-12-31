#!/usr/bin/env python3
"""Aplikasi web klasifikasi kematangan pisang (Gradio).

Jalankan:  python3 app.py   lalu buka http://localhost:7860
"""
import os
import time

import gradio as gr

from model import CLASSES, LABEL_TEXT, load_model, predict_pil

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, 'samples')
MODEL = load_model()


def classify(image):
    if image is None:
        return None, '<p>Unggah foto pisang terlebih dahulu.</p>'
    t0 = time.perf_counter()
    label, probs = predict_pil(MODEL, image)
    ms = (time.perf_counter() - t0) * 1000
    confidence = probs[label] * 100
    summary = (f'<div style="font-family:sans-serif">'
               f'<h2 style="margin:0">{LABEL_TEXT[label]} <small>({label})</small></h2>'
               f'<p style="margin:4px 0">Keyakinan {confidence:.1f}% · waktu inferensi {ms:.0f} ms (CPU)</p>'
               f'<p style="color:#666;font-size:13px">Model: MobileNetV2 fine-tuning (Exp 6B), '
               f'test accuracy 98,75% pada dataset Banana Ripeness. Hasil pada foto dari luar dataset '
               f'dapat berbeda.</p></div>')
    return {LABEL_TEXT[c]: probs[c] for c in CLASSES}, summary


examples = [os.path.join(SAMPLES, f) for f in sorted(os.listdir(SAMPLES))
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

with gr.Blocks(title='Klasifikasi Kematangan Pisang') as demo:
    gr.Markdown('# Klasifikasi Kematangan Pisang\nUnggah foto pisang untuk mengetahui apakah pisang '
                'tergolong mentah, matang, terlalu matang, atau busuk.')
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type='pil', label='Foto pisang', height=360)
            btn = gr.Button('Klasifikasi', variant='primary')
        with gr.Column():
            summary = gr.HTML()
            out = gr.Label(num_top_classes=4, label='Probabilitas per kelas')
    btn.click(classify, inputs=inp, outputs=[out, summary])
    inp.change(classify, inputs=inp, outputs=[out, summary])
    if examples:
        gr.Examples(examples=examples, inputs=inp, label='Contoh foto')

if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))

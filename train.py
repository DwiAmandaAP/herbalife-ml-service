"""Latih ulang model dari data sintetis dan simpan ke folder models/.
Pakai sebagai build command di Railway:  python train.py
"""
from app import modelku

if __name__ == "__main__":
    bundle = modelku.latih()
    modelku.simpan(bundle)
    print("Model disimpan. Metadata:", bundle["meta"])
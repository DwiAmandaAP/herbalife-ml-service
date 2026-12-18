"""Pelatihan, penyimpanan, dan pemuatan model (scikit-learn)."""
import logging

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from . import config
from .grid import FOKUS
from .synthetic import FITUR_FOKUS, FITUR_RATING, buat_data_fokus, buat_tubuh, matriks

log = logging.getLogger("ml")
NAMA_BERKAS = "ml_bundle.joblib"


def latih(n: int = 6000, seed: int = 42) -> dict:
    tubuh = buat_tubuh(n, seed)

    # 1) Prediksi physique rating dari komposisi tubuh
    X = matriks(tubuh, FITUR_RATING)
    y = tubuh["rating"].astype(int)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=0, stratify=None)
    m_rating = RandomForestClassifier(n_estimators=120, max_depth=14, random_state=0, n_jobs=1)
    m_rating.fit(Xa, ya)
    akurasi_rating = float(m_rating.score(Xb, yb))
    m_rating.fit(X, y)  # latih ulang dengan seluruh data

    # 2) Fokus rekomendasi olahraga
    Xf, yf = buat_data_fokus(tubuh)
    Xa, Xb, ya, yb = train_test_split(Xf, yf, test_size=0.2, random_state=0)
    m_fokus = RandomForestClassifier(n_estimators=120, max_depth=14, random_state=0, n_jobs=1)
    m_fokus.fit(Xa, ya)
    akurasi_fokus = float(m_fokus.score(Xb, yb))
    m_fokus.fit(Xf, yf)

    return {
        "rating": m_rating,
        "fokus": m_fokus,
        "meta": {
            "sumber_data": "sintetis",
            "n_data": n,
            "akurasi_rating": round(akurasi_rating, 3),
            "akurasi_fokus": round(akurasi_fokus, 3),
            "fitur_rating": FITUR_RATING,
            "fitur_fokus": FITUR_FOKUS,
            "label_fokus": FOKUS,
        },
    }


def simpan(bundle: dict) -> None:
    folder = config.model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, folder / NAMA_BERKAS, compress=3)


def muat_atau_latih() -> dict:
    berkas = config.model_dir() / NAMA_BERKAS
    if berkas.exists():
        try:
            return joblib.load(berkas)
        except Exception as e:  # berkas rusak / beda versi scikit-learn
            log.warning("Gagal memuat model (%s); melatih ulang.", e)

    log.info("Model belum ada; melatih dari data sintetis…")
    bundle = latih()
    try:
        simpan(bundle)
    except OSError as e:
        log.warning("Tidak dapat menyimpan model: %s", e)
    return bundle


def prediksi_rating(bundle: dict, fitur: list[float]) -> tuple[int, float, list[tuple[int, float]]]:
    model = bundle["rating"]
    proba = model.predict_proba(np.array([fitur]))[0]
    urut = np.argsort(proba)[::-1]
    kandidat = [(int(model.classes_[i]), float(proba[i])) for i in urut[:3] if proba[i] > 0]
    return kandidat[0][0], kandidat[0][1], kandidat


def prediksi_fokus(bundle: dict, fitur: list[float]) -> tuple[str, float]:
    model = bundle["fokus"]
    proba = model.predict_proba(np.array([fitur]))[0]
    i = int(np.argmax(proba))
    return FOKUS[int(model.classes_[i])], float(proba[i])
"""
Generator DATA SINTETIS untuk melatih model. Bukan data anggota nyata.
Ganti dengan data pemeriksaan asli (ekspor dari Laravel) bila sudah cukup banyak.
"""
import numpy as np

from .grid import FOKUS, fokus_aturan, rating_dari_komposisi

FITUR_RATING = [
    "jk", "usia", "tinggi_badan", "berat_badan", "lemak_tubuh", "kadar_air", "massa_otot",
    "kalori_istirahat", "usia_metabolisme", "massa_tulang", "lemak_perut",
]
FITUR_FOKUS = ["jk", "usia", "lemak_tubuh", "massa_otot", "lemak_perut", "rating", "target", "arah", "gap"]


def buat_tubuh(n: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    jk = rng.integers(0, 2, n)                      # 0 = L, 1 = P
    usia = rng.integers(18, 66, n).astype(float)
    tinggi = np.where(jk == 0, rng.normal(171, 6.5, n), rng.normal(158, 6, n))

    lemak = np.where(jk == 0, rng.normal(21, 7, n), rng.normal(30, 7, n)) + (usia - 35) * 0.08
    lemak = np.clip(lemak, 4, 55)
    lean = 100 - lemak
    rasio = np.where(jk == 0, rng.normal(0.53, 0.05, n), rng.normal(0.47, 0.045, n))
    otot = np.clip(lean * rasio, 15, 60)

    bmi = np.clip(15 + lemak * 0.28 + rng.normal(0, 1.5, n), 15, 45)
    berat = bmi * (tinggi / 100) ** 2
    air = np.clip(lean * 0.72 + rng.normal(0, 1.5, n), 35, 75)
    tulang = np.clip(berat * np.where(jk == 0, 0.045, 0.038) + rng.normal(0, 0.15, n), 1.5, 5.0)

    bmr = 10 * berat + 6.25 * tinggi - 5 * usia + np.where(jk == 0, 5, -161)
    kalori = np.clip(bmr * rng.normal(1.0, 0.04, n), 800, 3500)
    usia_metab = np.clip(usia + 0.4 * (lemak - np.where(jk == 0, 20, 29)) + rng.normal(0, 3, n), 18, 80)
    lemak_perut = np.clip(np.round(1 + (lemak - 10) * 0.35 + (usia - 30) * 0.07 + rng.normal(0, 1.5, n)), 1, 30)

    rating = np.array([
        rating_dari_komposisi(lemak[i], otot[i], "L" if jk[i] == 0 else "P", usia[i]) for i in range(n)
    ])
    # derau label ±1 pada 6% data, agar model tidak sekadar menghafal ambang
    geser = rng.random(n) < 0.06
    rating = np.clip(rating + geser * rng.choice([-1, 1], n), 1, 9)

    return {
        "jk": jk.astype(float), "usia": usia, "tinggi_badan": tinggi, "berat_badan": berat,
        "lemak_tubuh": lemak, "kadar_air": air, "massa_otot": otot, "kalori_istirahat": kalori,
        "usia_metabolisme": usia_metab, "massa_tulang": tulang, "lemak_perut": lemak_perut,
        "rating": rating,
    }


def matriks(data: dict, kolom: list[str]) -> np.ndarray:
    return np.column_stack([data[k] for k in kolom])


def buat_data_fokus(tubuh: dict, seed: int = 7):
    """Pasangkan tiap orang dengan target acak; label = fokus aturan + derau 8%."""
    rng = np.random.default_rng(seed)
    n = len(tubuh["rating"])
    target = rng.integers(1, 10, n)
    rating = tubuh["rating"].astype(int)

    label = np.array([FOKUS.index(fokus_aturan(int(r), int(t))) for r, t in zip(rating, target)])
    acak = rng.random(n) < 0.08
    label = np.where(acak, rng.integers(0, len(FOKUS), n), label)

    d = dict(tubuh)
    d["target"] = target.astype(float)
    d["rating"] = rating.astype(float)
    d["arah"] = np.sign(target - rating).astype(float)
    d["gap"] = np.abs(target - rating).astype(float)
    return matriks(d, FITUR_FOKUS), label
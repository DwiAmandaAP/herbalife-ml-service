"""Proyeksi tren jangka pendek dengan regresi linear (OLS) beserta selang prediksi 95%."""
from datetime import date, timedelta
from statistics import median

import numpy as np
from scipy import stats

MAKS_TITIK = 12  # hanya titik terbaru yang dipakai; tren lama tidak relevan
BATAS_BAWAAN = {"berat_badan": (20.0, 300.0), "lemak_tubuh": (1.0, 70.0)}


class DataKurang(ValueError):
    pass


def proyeksikan(parameter: str, riwayat: list[tuple[date, float]], langkah: int,
                min_nilai: float | None = None, maks_nilai: float | None = None) -> dict:
    # satu nilai per tanggal (rata-rata bila ganda), urut naik, ambil titik terbaru
    per_tanggal: dict[date, list[float]] = {}
    for t, v in riwayat:
        per_tanggal.setdefault(t, []).append(v)
    titik = sorted((t, float(np.mean(v))) for t, v in per_tanggal.items())[-MAKS_TITIK:]

    if len(titik) < 3:
        raise DataKurang("Minimal 3 tanggal pemeriksaan berbeda diperlukan untuk proyeksi.")

    t0 = titik[0][0]
    x = np.array([(t - t0).days for t, _ in titik], dtype=float)
    y = np.array([v for _, v in titik], dtype=float)
    n = len(x)

    kemiringan, intersep = np.polyfit(x, y, 1)
    sisa = y - (kemiringan * x + intersep)
    sigma = float(np.sqrt(np.sum(sisa**2) / (n - 2)))
    sxx = float(np.sum((x - x.mean()) ** 2))
    kritis = float(stats.t.ppf(0.975, n - 2))

    selisih = [(titik[i + 1][0] - titik[i][0]).days for i in range(n - 1)]
    interval = int(min(60, max(1, median(selisih)))) if selisih else 7

    bawah, atas = BATAS_BAWAAN.get(parameter, (None, None))
    bawah = min_nilai if min_nilai is not None else bawah
    atas = maks_nilai if maks_nilai is not None else atas

    def jepit(v: float) -> float:
        if bawah is not None:
            v = max(bawah, v)
        if atas is not None:
            v = min(atas, v)
        return v

    prediksi = []
    for k in range(1, langkah + 1):
        xk = x[-1] + k * interval
        nilai = kemiringan * xk + intersep
        se = sigma * np.sqrt(1 + 1 / n + (xk - x.mean()) ** 2 / sxx)
        prediksi.append({
            "tanggal": (titik[-1][0] + timedelta(days=k * interval)).isoformat(),
            "nilai": round(jepit(float(nilai)), 1),
            "batas_bawah": round(jepit(float(nilai - kritis * se)), 1),
            "batas_atas": round(jepit(float(nilai + kritis * se)), 1),
        })

    per_minggu = float(kemiringan * 7)
    ambang = 0.002 * abs(float(y.mean()))  # <0,2% per minggu dianggap stabil
    arah = "stabil" if abs(per_minggu) < ambang else ("naik" if per_minggu > 0 else "turun")

    return {
        "parameter": parameter,
        "arah": arah,
        "perubahan_per_minggu": round(per_minggu, 2),
        "jumlah_titik": n,
        "interval_hari": interval,
        "prediksi": prediksi,
    }
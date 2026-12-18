from datetime import date, timedelta

import pytest

from app import grid
from tests.conftest import KUNCI

REK = "/v1/rekomendasi"
PHY = "/v1/prediksi/physique"
TREN = "/v1/prediksi/tren"

TUBUH = {
    "jenis_kelamin": "L", "usia": 30, "tinggi_badan": 172, "berat_badan": 68, "lemak_tubuh": 11,
    "kadar_air": 62, "massa_otot": 46, "kalori_istirahat": 1700, "usia_metabolisme": 24,
    "massa_tulang": 3.1, "lemak_perut": 2,
}


# ---------- umum / keamanan ----------

def test_health_tanpa_autentikasi(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["model_siap"] is True
    assert r.json()["meta"]["sumber_data"] == "sintetis"


def test_endpoint_v1_wajib_api_key(client):
    body = {"physique_rating": 5, "physique_target": 7}
    assert client.post(REK, json=body).status_code == 401
    assert client.post(REK, json=body, headers={"X-API-Key": "salah"}).status_code == 401
    assert client.post(REK, json=body, headers=KUNCI).status_code == 200


def test_server_tanpa_api_key_menolak(client, monkeypatch):
    monkeypatch.delenv("API_KEY")
    assert client.post(REK, json={"physique_rating": 5, "physique_target": 7}, headers=KUNCI).status_code == 503


def test_kualitas_model_sintetis_wajar(client):
    meta = client.get("/health").json()["meta"]
    assert meta["akurasi_rating"] >= 0.8
    assert meta["akurasi_fokus"] >= 0.8


# ---------- rekomendasi ----------

def test_rekomendasi_aturan_tanpa_fitur_tubuh(client):
    r = client.post(REK, json={"physique_rating": 5, "physique_target": 7}, headers=KUNCI).json()
    assert r["gap_score"] == 2 and r["arah"] == "naik" and r["kategori_gap"] == "kecil"
    assert r["sumber"] == "aturan" and r["kepercayaan"] is None
    assert r["fokus"] in grid.FOKUS and r["fokus_teks"]


def test_rekomendasi_ml_bila_fitur_lengkap(client):
    body = {"physique_rating": 2, "physique_target": 5, "jenis_kelamin": "L", "usia": 35,
            "lemak_tubuh": 27, "massa_otot": 36, "lemak_perut": 12}
    r = client.post(REK, json=body, headers=KUNCI).json()
    assert r["sumber"] == "ml" and 0 < r["kepercayaan"] <= 1
    assert r["fokus"] == "kurangi_lemak"   # 2 → 5: lemak tinggi → standar, otot sama-ish


def test_gap_nol_dipertahankan(client):
    r = client.post(REK, json={"physique_rating": 6, "physique_target": 6}, headers=KUNCI).json()
    assert (r["gap_score"], r["arah"], r["kategori_gap"], r["fokus"]) == (0, "tetap", "tercapai", "pertahankan")


@pytest.mark.parametrize("gap,kategori", [(0, "tercapai"), (1, "kecil"), (2, "kecil"), (3, "sedang"), (4, "sedang"), (5, "besar"), (8, "besar")])
def test_kategori_gap(gap, kategori):
    assert grid.kategori_gap(gap) == kategori


@pytest.mark.parametrize("rating,target,fokus", [
    (1, 5, "rekomposisi"),     # lemak tinggi→standar, otot rendah→standar
    (2, 4, "kurangi_lemak"),   # lemak tinggi→standar, otot standar→rendah
    (4, 6, "bangun_otot"),     # lemak sama, otot rendah→tinggi
    (7, 5, "tambah_massa"),    # lemak rendah→standar
    (6, 5, "pertahankan"),     # lemak sama, otot target lebih rendah
    (3, 3, "pertahankan"),
])
def test_fokus_aturan(rating, target, fokus):
    assert grid.fokus_aturan(rating, target) == fokus


@pytest.mark.parametrize("body", [
    {"physique_rating": 0, "physique_target": 5},
    {"physique_rating": 5, "physique_target": 10},
    {"physique_rating": 5},
    {"physique_rating": 5, "physique_target": 5, "jenis_kelamin": "X"},
])
def test_rekomendasi_input_tidak_valid(client, body):
    assert client.post(REK, json=body, headers=KUNCI).status_code == 422


# ---------- prediksi physique ----------

def test_prediksi_physique_kasus_jelas(client):
    r = client.post(PHY, json=TUBUH, headers=KUNCI).json()
    assert r["physique_rating"] == 9            # lemak rendah + otot tinggi
    assert 0 < r["kepercayaan"] <= 1
    assert r["kandidat"][0]["rating"] == 9
    assert sum(k["probabilitas"] for k in r["kandidat"]) <= 1.0001

    gemuk = {**TUBUH, "lemak_tubuh": 40, "massa_otot": 28, "berat_badan": 105, "kadar_air": 45, "lemak_perut": 20, "usia_metabolisme": 50}
    assert client.post(PHY, json=gemuk, headers=KUNCI).json()["physique_rating"] == 1


def test_prediksi_physique_validasi(client):
    assert client.post(PHY, json={**TUBUH, "lemak_tubuh": -5}, headers=KUNCI).status_code == 422
    assert client.post(PHY, json={k: v for k, v in TUBUH.items() if k != "massa_otot"}, headers=KUNCI).status_code == 422


# ---------- prediksi tren ----------

def riwayat(nilai, awal=date(2026, 1, 3), selang=7):
    return [{"tanggal": (awal + timedelta(days=selang * i)).isoformat(), "nilai": v} for i, v in enumerate(nilai)]


def test_tren_turun_linear(client):
    body = {"parameter": "berat_badan", "riwayat": riwayat([80, 79, 78, 77, 76]), "langkah": 3}
    r = client.post(TREN, json=body, headers=KUNCI).json()
    assert r["arah"] == "turun" and r["perubahan_per_minggu"] == -1.0
    assert [p["nilai"] for p in r["prediksi"]] == [75.0, 74.0, 73.0]
    assert r["prediksi"][0]["tanggal"] == "2026-02-07"      # 3 Jan + 4*7 hari + 7 hari
    assert r["interval_hari"] == 7 and r["jumlah_titik"] == 5
    assert all(p["batas_bawah"] <= p["nilai"] <= p["batas_atas"] for p in r["prediksi"])


def test_tren_stabil_dan_naik(client):
    stabil = client.post(TREN, json={"parameter": "lemak_tubuh", "riwayat": riwayat([25, 25, 25, 25])}, headers=KUNCI).json()
    assert stabil["arah"] == "stabil" and len(stabil["prediksi"]) == 4   # langkah default 4

    naik = client.post(TREN, json={"parameter": "berat_badan", "riwayat": riwayat([60, 61, 62])}, headers=KUNCI).json()
    assert naik["arah"] == "naik"


def test_tren_data_kurang(client):
    r = client.post(TREN, json={"parameter": "berat_badan", "riwayat": riwayat([70, 69])}, headers=KUNCI)
    assert r.status_code == 422 and "Minimal 3" in r.json()["detail"]

    sama = [{"tanggal": "2026-01-01", "nilai": v} for v in (70, 71, 72)]   # 1 tanggal saja
    assert client.post(TREN, json={"parameter": "berat_badan", "riwayat": sama}, headers=KUNCI).status_code == 422


def test_tren_dibatasi_rentang_wajar(client):
    body = {"parameter": "lemak_tubuh", "riwayat": riwayat([6, 4, 2]), "langkah": 6}
    nilai = [p["nilai"] for p in client.post(TREN, json=body, headers=KUNCI).json()["prediksi"]]
    assert min(nilai) >= 1.0   # batas bawah bawaan lemak_tubuh


def test_tren_validasi_input(client):
    assert client.post(TREN, json={"parameter": "x", "riwayat": riwayat([1, 2, 3]), "langkah": 99}, headers=KUNCI).status_code == 422
    assert client.post(TREN, json={"parameter": "x", "riwayat": [{"tanggal": "bukan", "nilai": 1}]}, headers=KUNCI).status_code == 422


def test_tren_hanya_memakai_titik_terbaru(client):
    lama_naik = [50 + i for i in range(10)]                # tren lama naik
    baru_turun = [80 - i for i in range(12)]               # 12 titik terbaru turun
    body = {"parameter": "berat_badan", "riwayat": riwayat(lama_naik + baru_turun)}
    assert client.post(TREN, json=body, headers=KUNCI).json()["arah"] == "turun"
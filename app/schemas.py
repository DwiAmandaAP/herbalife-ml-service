from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class RekomendasiIn(BaseModel):
    physique_rating: int = Field(ge=1, le=9)
    physique_target: int = Field(ge=1, le=9)
    # Opsional; bila SEMUA terisi dipakai model ML, selain itu memakai aturan dasar.
    jenis_kelamin: Literal["L", "P"] | None = None
    usia: int | None = Field(default=None, ge=1, le=120)
    lemak_tubuh: float | None = Field(default=None, ge=1, le=70)
    massa_otot: float | None = Field(default=None, ge=10, le=80)
    lemak_perut: int | None = Field(default=None, ge=1, le=59)


class RekomendasiOut(BaseModel):
    gap_score: int
    arah: Literal["naik", "turun", "tetap"]
    kategori_gap: str
    fokus: str
    fokus_teks: str
    kepercayaan: float | None
    sumber: Literal["ml", "aturan"]


class TubuhIn(BaseModel):
    jenis_kelamin: Literal["L", "P"]
    usia: int = Field(ge=1, le=120)
    tinggi_badan: float = Field(ge=100, le=250)
    berat_badan: float = Field(ge=20, le=300)
    lemak_tubuh: float = Field(ge=1, le=70)
    kadar_air: float = Field(ge=20, le=80)
    massa_otot: float = Field(ge=10, le=80)
    kalori_istirahat: int = Field(ge=500, le=5000)
    usia_metabolisme: int = Field(ge=1, le=120)
    massa_tulang: float = Field(ge=0.5, le=10)
    lemak_perut: int = Field(ge=1, le=59)


class Kandidat(BaseModel):
    rating: int
    probabilitas: float


class PhysiqueOut(BaseModel):
    physique_rating: int
    kepercayaan: float
    kandidat: list[Kandidat]


class TitikRiwayat(BaseModel):
    tanggal: date
    nilai: float


class TrenIn(BaseModel):
    parameter: str = Field(min_length=1, max_length=40)
    riwayat: list[TitikRiwayat] = Field(min_length=1, max_length=400)
    langkah: int = Field(default=4, ge=1, le=12)
    min_nilai: float | None = None
    maks_nilai: float | None = None


class TitikPrediksi(BaseModel):
    tanggal: date
    nilai: float
    batas_bawah: float
    batas_atas: float


class TrenOut(BaseModel):
    parameter: str
    arah: Literal["naik", "turun", "stabil"]
    perubahan_per_minggu: float
    jumlah_titik: int
    interval_hari: int
    prediksi: list[TitikPrediksi]
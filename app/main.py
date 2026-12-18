"""HerbaLife Track ML — layanan API untuk rekomendasi olahraga dan prediksi (dipanggil oleh Laravel)."""
import hmac
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request

from . import config, grid, modelku, tren
from .schemas import PhysiqueOut, RekomendasiIn, RekomendasiOut, TrenIn, TrenOut, TubuhIn
from .synthetic import FITUR_RATING

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = modelku.muat_atau_latih()
    yield


app = FastAPI(title="HerbaLife Track ML", version=config.VERSI, lifespan=lifespan)


def periksa_kunci(x_api_key: str | None = Header(default=None)) -> None:
    kunci = config.api_key()
    if not kunci:
        raise HTTPException(status_code=503, detail="API_KEY belum dikonfigurasi di server.")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), kunci.encode()):
        raise HTTPException(status_code=401, detail="API key tidak valid.")


@app.get("/health")
def health(request: Request):
    """Tanpa autentikasi; dipakai Railway healthcheck dan untuk membangunkan server."""
    bundle = getattr(request.app.state, "bundle", None)
    return {
        "status": "ok",
        "versi": config.VERSI,
        "model_siap": bundle is not None,
        "meta": bundle["meta"] if bundle else None,
    }


@app.post("/v1/rekomendasi", response_model=RekomendasiOut, dependencies=[Depends(periksa_kunci)])
def rekomendasi(data: RekomendasiIn, request: Request):
    gap = grid.gap_score(data.physique_rating, data.physique_target)
    arah = grid.arah(data.physique_rating, data.physique_target)

    lengkap = None not in (data.jenis_kelamin, data.usia, data.lemak_tubuh, data.massa_otot, data.lemak_perut)
    if lengkap:
        fitur = [
            0.0 if data.jenis_kelamin == "L" else 1.0, float(data.usia), data.lemak_tubuh, data.massa_otot,
            float(data.lemak_perut), float(data.physique_rating), float(data.physique_target),
            float((data.physique_target > data.physique_rating) - (data.physique_target < data.physique_rating)),
            float(gap),
        ]
        fokus, yakin = modelku.prediksi_fokus(request.app.state.bundle, fitur)
        sumber, kepercayaan = "ml", round(yakin, 3)
    else:
        fokus, sumber, kepercayaan = grid.fokus_aturan(data.physique_rating, data.physique_target), "aturan", None

    return RekomendasiOut(
        gap_score=gap, arah=arah, kategori_gap=grid.kategori_gap(gap),
        fokus=fokus, fokus_teks=grid.FOKUS_TEKS[fokus], kepercayaan=kepercayaan, sumber=sumber,
    )


@app.post("/v1/prediksi/physique", response_model=PhysiqueOut, dependencies=[Depends(periksa_kunci)])
def prediksi_physique(data: TubuhIn, request: Request):
    nilai = data.model_dump()
    nilai["jk"] = 0.0 if data.jenis_kelamin == "L" else 1.0
    fitur = [float(nilai[k]) for k in FITUR_RATING]
    rating, yakin, kandidat = modelku.prediksi_rating(request.app.state.bundle, fitur)

    return PhysiqueOut(
        physique_rating=rating, kepercayaan=round(yakin, 3),
        kandidat=[{"rating": r, "probabilitas": round(p, 3)} for r, p in kandidat],
    )


@app.post("/v1/prediksi/tren", response_model=TrenOut, dependencies=[Depends(periksa_kunci)])
def prediksi_tren(data: TrenIn):
    try:
        hasil = tren.proyeksikan(
            data.parameter, [(t.tanggal, t.nilai) for t in data.riwayat], data.langkah,
            data.min_nilai, data.maks_nilai,
        )
    except tren.DataKurang as e:
        raise HTTPException(status_code=422, detail=str(e))
    return hasil
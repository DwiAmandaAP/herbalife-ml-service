"""
Aturan dasar (tanpa ML): kategori physique rating, gap score, dan fokus latihan.

Physique rating 1-9 mengikuti grid 3x3 (kategori lemak x kategori otot):

              otot rendah | otot standar | otot tinggi
  lemak tinggi      1     |      2       |      3
  lemak standar     4     |      5       |      6
  lemak rendah      7     |      8       |      9

Ambang batas di bawah ini PERKIRAAN untuk data sintetis. Ganti dengan ambang resmi
alat ukur / klien sebelum dipakai pada data nyata.
"""

# rating -> (indeks lemak, indeks otot); lemak: 0 tinggi, 1 standar, 2 rendah; otot: 0 rendah, 1 standar, 2 tinggi
GRID = {1: (0, 0), 2: (0, 1), 3: (0, 2), 4: (1, 0), 5: (1, 1), 6: (1, 2), 7: (2, 0), 8: (2, 1), 9: (2, 2)}
GRID_BALIK = {v: k for k, v in GRID.items()}


def kategori_lemak(lemak: float, jk: str, usia: float) -> int:
    koreksi = max(0.0, (usia - 30) / 10.0)  # ambang naik ~1 poin per dekade setelah 30 tahun
    if jk == "L":
        rendah, tinggi = 13 + koreksi, 22 + koreksi
    else:
        rendah, tinggi = 22 + koreksi, 32 + koreksi
    if lemak > tinggi:
        return 0
    if lemak <= rendah:
        return 2
    return 1


def kategori_otot(otot: float, jk: str) -> int:
    rendah, tinggi = (33, 42) if jk == "L" else (28, 35)
    if otot < rendah:
        return 0
    if otot > tinggi:
        return 2
    return 1


def rating_dari_komposisi(lemak: float, otot: float, jk: str, usia: float) -> int:
    return GRID_BALIK[(kategori_lemak(lemak, jk, usia), kategori_otot(otot, jk))]


def gap_score(rating: int, target: int) -> int:
    return abs(target - rating)


def arah(rating: int, target: int) -> str:
    return "tetap" if target == rating else ("naik" if target > rating else "turun")


def kategori_gap(gap: int) -> str:
    """Default yang sama dengan seeder Laravel; tabel aturan_rekomendasi di Laravel tetap rujukan utama."""
    if gap == 0:
        return "tercapai"
    if gap <= 2:
        return "kecil"
    if gap <= 4:
        return "sedang"
    return "besar"


FOKUS = ["pertahankan", "kurangi_lemak", "bangun_otot", "rekomposisi", "tambah_massa"]

FOKUS_TEKS = {
    "pertahankan": "Pertahankan kondisi saat ini dengan latihan rutin dan pola makan seimbang.",
    "kurangi_lemak": "Fokus mengurangi lemak tubuh: perbanyak kardio dan aktivitas harian.",
    "bangun_otot": "Fokus membangun massa otot: latihan beban progresif dengan asupan protein cukup.",
    "rekomposisi": "Fokus rekomposisi: kombinasikan latihan beban dengan kardio untuk menurunkan lemak sambil menambah otot.",
    "tambah_massa": "Fokus menambah massa tubuh: latihan beban dengan asupan energi dan protein yang memadai.",
}


def fokus_aturan(rating: int, target: int) -> str:
    """Membandingkan posisi grid kondisi saat ini dengan posisi target."""
    if rating == target:
        return "pertahankan"
    lemak_s, otot_s = GRID[rating]
    lemak_t, otot_t = GRID[target]
    kurangi_lemak = lemak_t > lemak_s   # indeks lebih besar = lemak lebih rendah
    tambah_lemak = lemak_t < lemak_s
    tambah_otot = otot_t > otot_s

    if kurangi_lemak and tambah_otot:
        return "rekomposisi"
    if kurangi_lemak:
        return "kurangi_lemak"
    if tambah_lemak:
        return "tambah_massa"
    if tambah_otot:
        return "bangun_otot"
    return "pertahankan"  # lemak sama dan otot target lebih rendah/sama: tidak perlu latihan khusus
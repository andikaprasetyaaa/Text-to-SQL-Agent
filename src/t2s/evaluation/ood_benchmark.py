"""Out-of-distribution 50-question Indonesian Text-to-SQL benchmark (PRD §12).

Builds a brand-new, non-Spider SQLite database (`toko_buku_nusantara`) and 50 hand-crafted
Indonesian questions + gold SQLite queries spanning simple selects, multi-table JOINs,
aggregations, GROUP BY/HAVING, ORDER BY/LIMIT, nested subqueries/CTEs, NULL handling,
and set operations (UNION/INTERSECT/EXCEPT).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from t2s.agent.prompts import build_chat_messages, format_sft_target
from t2s.data.validate import classify_sql_difficulty
from t2s.schema.retriever import retrieve_and_fit_schema
from t2s.schema.serializer import introspect_sqlite_schema

OOD_DB_ID = "toko_buku_nusantara"

_SCHEMA_AND_SEED_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE kategori (
    id_kategori INTEGER PRIMARY KEY,
    nama_kategori TEXT NOT NULL,
    rak TEXT NOT NULL
);

CREATE TABLE pelanggan (
    id_pelanggan INTEGER PRIMARY KEY,
    nama TEXT NOT NULL,
    kota TEXT,
    tingkat_member TEXT NOT NULL,
    tanggal_daftar TEXT NOT NULL
);

CREATE TABLE buku (
    id_buku INTEGER PRIMARY KEY,
    judul TEXT NOT NULL,
    penulis TEXT NOT NULL,
    id_kategori INTEGER NOT NULL,
    harga REAL NOT NULL,
    stok INTEGER NOT NULL,
    tahun_terbit INTEGER NOT NULL,
    FOREIGN KEY (id_kategori) REFERENCES kategori(id_kategori)
);

CREATE TABLE pesanan (
    id_pesanan INTEGER PRIMARY KEY,
    id_pelanggan INTEGER NOT NULL,
    tanggal_pesan TEXT NOT NULL,
    status TEXT NOT NULL,
    metode_bayar TEXT NOT NULL,
    diskon_persen REAL,
    FOREIGN KEY (id_pelanggan) REFERENCES pelanggan(id_pelanggan)
);

CREATE TABLE detail_pesanan (
    id_detail INTEGER PRIMARY KEY,
    id_pesanan INTEGER NOT NULL,
    id_buku INTEGER NOT NULL,
    jumlah INTEGER NOT NULL,
    harga_satuan REAL NOT NULL,
    FOREIGN KEY (id_pesanan) REFERENCES pesanan(id_pesanan),
    FOREIGN KEY (id_buku) REFERENCES buku(id_buku)
);

INSERT INTO kategori (id_kategori, nama_kategori, rak) VALUES
    (1, 'Teknologi', 'A1'),
    (2, 'Fiksi', 'B1'),
    (3, 'Bisnis', 'A2'),
    (4, 'Sejarah', 'C1'),
    (5, 'Sains', 'C2');

INSERT INTO pelanggan (id_pelanggan, nama, kota, tingkat_member, tanggal_daftar) VALUES
    (1, 'Budi Santoso', 'Jakarta', 'Gold', '2024-01-15'),
    (2, 'Siti Rahmawati', 'Bandung', 'Silver', '2024-02-20'),
    (3, 'Andi Wijaya', 'Surabaya', 'Gold', '2024-03-10'),
    (4, 'Dewi Lestari', 'Jakarta', 'Bronze', '2024-04-05'),
    (5, 'Rizky Pratama', 'Yogyakarta', 'Silver', '2024-05-12'),
    (6, 'Putri Amelia', 'Bandung', 'Gold', '2024-06-18'),
    (7, 'Hendra Kusuma', 'Medan', 'Bronze', '2024-07-22'),
    (8, 'Nadia Safitri', NULL, 'Bronze', '2024-08-30');

INSERT INTO buku (id_buku, judul, penulis, id_kategori, harga, stok, tahun_terbit) VALUES
    (1, 'Belajar SQL Praktis', 'Rahmat Hidayat', 1, 125000.0, 40, 2023),
    (2, 'Arsitektur Machine Learning', 'Dian Permata', 1, 210000.0, 15, 2025),
    (3, 'Pemrograman Python Modern', 'Rahmat Hidayat', 1, 150000.0, 25, 2024),
    (4, 'Senja di Pelabuhan', 'Ayu Utami', 2, 85000.0, 50, 2021),
    (5, 'Langit Nusantara', 'Tere Liye', 2, 95000.0, 30, 2022),
    (6, 'Strategi Startup Digital', 'Fajar Nugroho', 3, 135000.0, 20, 2024),
    (7, 'Keuangan untuk Pemula', 'Rina Kartika', 3, 110000.0, 35, 2022),
    (8, 'Jejak Rempah Nusantara', 'Slamet Mulyono', 4, 145000.0, 12, 2020),
    (9, 'Kerajaan Maritim Kuno', 'Slamet Mulyono', 4, 160000.0, 8, 2023),
    (10, 'Fisika Kuantum Dasar', 'Bambang Suryo', 5, 195000.0, 10, 2025),
    (11, 'Biologi Molekuler', 'Lestari Putri', 5, 180000.0, 0, 2021),
    (12, 'Jejak Hujan di Bandung', 'Ayu Utami', 2, 90000.0, 18, 2024);

INSERT INTO pesanan
    (id_pesanan, id_pelanggan, tanggal_pesan, status, metode_bayar, diskon_persen)
VALUES
    (101, 1, '2025-01-10', 'Selesai', 'Transfer', 10.0),
    (102, 2, '2025-01-14', 'Selesai', 'QRIS', NULL),
    (103, 1, '2025-02-02', 'Selesai', 'Kartu Kredit', 15.0),
    (104, 3, '2025-02-18', 'Selesai', 'Transfer', 5.0),
    (105, 4, '2025-03-05', 'Dibatalkan', 'COD', NULL),
    (106, 5, '2025-03-19', 'Selesai', 'QRIS', 10.0),
    (107, 6, '2025-04-01', 'Diproses', 'Transfer', 20.0),
    (108, 3, '2025-04-12', 'Selesai', 'QRIS', NULL),
    (109, 2, '2025-05-08', 'Selesai', 'Kartu Kredit', 5.0),
    (110, 7, '2025-05-20', 'Diproses', 'COD', NULL);

INSERT INTO detail_pesanan (id_detail, id_pesanan, id_buku, jumlah, harga_satuan) VALUES
    (1, 101, 1, 2, 125000.0),
    (2, 101, 4, 1, 85000.0),
    (3, 102, 5, 3, 95000.0),
    (4, 103, 2, 1, 210000.0),
    (5, 103, 3, 2, 150000.0),
    (6, 104, 6, 1, 135000.0),
    (7, 104, 8, 2, 145000.0),
    (8, 105, 7, 1, 110000.0),
    (9, 106, 1, 1, 125000.0),
    (10, 106, 10, 1, 195000.0),
    (11, 107, 2, 2, 210000.0),
    (12, 108, 9, 1, 160000.0),
    (13, 108, 12, 2, 90000.0),
    (14, 109, 3, 1, 150000.0),
    (15, 109, 7, 2, 110000.0),
    (16, 110, 4, 2, 85000.0);
"""

# 50 hand-crafted Indonesian questions + verified gold SQLite queries (PRD §12)
OOD_QUESTIONS_50: tuple[tuple[str, str], ...] = (
    # --- Simple SELECT, filtering, DISTINCT, LIKE, IS NULL (1-10) ---
    ("Berapa jumlah total pelanggan yang terdaftar?", "SELECT COUNT(*) FROM pelanggan"),
    ("Tampilkan semua judul buku yang tersedia beserta harganya.", "SELECT judul, harga FROM buku"),
    (
        "Siapa saja pelanggan yang berasal dari kota Jakarta?",
        "SELECT nama FROM pelanggan WHERE kota = 'Jakarta'",
    ),
    (
        "Sebutkan semua kota pelanggan yang unik dan tidak kosong.",
        "SELECT DISTINCT kota FROM pelanggan WHERE kota IS NOT NULL",
    ),
    (
        "Tampilkan nama pelanggan yang kolom kotanya belum diisi (NULL).",
        "SELECT nama FROM pelanggan WHERE kota IS NULL",
    ),
    (
        "Buku apa saja yang stoknya habis (stok sama dengan 0)?",
        "SELECT judul FROM buku WHERE stok = 0",
    ),
    (
        "Tampilkan judul dan tahun terbit buku yang terbit setelah tahun 2023.",
        "SELECT judul, tahun_terbit FROM buku WHERE tahun_terbit > 2023",
    ),
    (
        "Cari judul buku yang mengandung kata 'Nusantara'.",
        "SELECT judul FROM buku WHERE judul LIKE '%Nusantara%'",
    ),
    (
        "Tampilkan id pesanan yang tidak memiliki diskon (diskon_persen NULL).",
        "SELECT id_pesanan FROM pesanan WHERE diskon_persen IS NULL",
    ),
    (
        "Sebutkan semua pesanan yang berstatus 'Selesai' dengan metode bayar 'QRIS'.",
        (
            "SELECT id_pesanan, tanggal_pesan FROM pesanan "
            "WHERE status = 'Selesai' AND metode_bayar = 'QRIS'"
        ),
    ),
    # --- Aggregations, GROUP BY, HAVING (11-20) ---
    ("Berapa harga rata-rata seluruh buku di toko?", "SELECT AVG(harga) FROM buku"),
    (
        "Berapa harga buku termurah dan termahal?",
        "SELECT MIN(harga), MAX(harga) FROM buku",
    ),
    ("Berapa total stok seluruh buku yang dimiliki toko?", "SELECT SUM(stok) FROM buku"),
    (
        "Hitung jumlah pelanggan untuk setiap tingkat member.",
        "SELECT tingkat_member, COUNT(*) FROM pelanggan GROUP BY tingkat_member",
    ),
    (
        "Hitung jumlah pesanan untuk masing-masing status pesanan.",
        "SELECT status, COUNT(*) FROM pesanan GROUP BY status",
    ),
    (
        "Tampilkan metode pembayaran yang digunakan lebih dari 2 kali.",
        "SELECT metode_bayar, COUNT(*) FROM pesanan GROUP BY metode_bayar HAVING COUNT(*) > 2",
    ),
    (
        "Siapa saja penulis yang menulis lebih dari satu judul buku?",
        "SELECT penulis, COUNT(*) FROM buku GROUP BY penulis HAVING COUNT(*) > 1",
    ),
    (
        "Hitung rata-rata harga buku berdasarkan tahun terbitnya.",
        "SELECT tahun_terbit, AVG(harga) FROM buku GROUP BY tahun_terbit",
    ),
    (
        "Berapa rata-rata persentase diskon untuk pesanan yang mendapat diskon?",
        "SELECT AVG(diskon_persen) FROM pesanan WHERE diskon_persen IS NOT NULL",
    ),
    (
        "Hitung total kuantitas buku yang terjual di seluruh detail pesanan.",
        "SELECT SUM(jumlah) FROM detail_pesanan",
    ),
    # --- Multi-table JOINs (21-32) ---
    (
        "Tampilkan judul buku beserta nama kategorinya.",
        (
            "SELECT b.judul, k.nama_kategori FROM buku AS b "
            "JOIN kategori AS k ON b.id_kategori = k.id_kategori"
        ),
    ),
    (
        "Sebutkan judul semua buku dalam kategori 'Teknologi'.",
        (
            "SELECT b.judul FROM buku AS b "
            "JOIN kategori AS k ON b.id_kategori = k.id_kategori "
            "WHERE k.nama_kategori = 'Teknologi'"
        ),
    ),
    (
        "Hitung jumlah buku untuk setiap nama kategori.",
        (
            "SELECT k.nama_kategori, COUNT(b.id_buku) FROM kategori AS k "
            "LEFT JOIN buku AS b ON k.id_kategori = b.id_kategori "
            "GROUP BY k.nama_kategori"
        ),
    ),
    (
        "Berapa total stok buku pada rak 'A1'?",
        (
            "SELECT SUM(b.stok) FROM buku AS b "
            "JOIN kategori AS k ON b.id_kategori = k.id_kategori WHERE k.rak = 'A1'"
        ),
    ),
    (
        "Tampilkan id pesanan, tanggal pesan, dan nama pelanggannya untuk semua pesanan.",
        (
            "SELECT p.id_pesanan, p.tanggal_pesan, pl.nama FROM pesanan AS p "
            "JOIN pelanggan AS pl ON p.id_pelanggan = pl.id_pelanggan"
        ),
    ),
    (
        "Siapa saja pelanggan member 'Gold' yang pernah melakukan pesanan?",
        (
            "SELECT DISTINCT pl.nama FROM pelanggan AS pl "
            "JOIN pesanan AS p ON pl.id_pelanggan = p.id_pelanggan "
            "WHERE pl.tingkat_member = 'Gold'"
        ),
    ),
    (
        "Hitung jumlah pesanan yang dilakukan oleh setiap pelanggan yang pernah memesan.",
        (
            "SELECT pl.nama, COUNT(p.id_pesanan) FROM pelanggan AS pl "
            "JOIN pesanan AS p ON pl.id_pelanggan = p.id_pelanggan "
            "GROUP BY pl.id_pelanggan, pl.nama"
        ),
    ),
    (
        "Tampilkan judul buku yang dipesan pada pesanan nomor 101 beserta jumlahnya.",
        (
            "SELECT b.judul, d.jumlah FROM detail_pesanan AS d "
            "JOIN buku AS b ON d.id_buku = b.id_buku WHERE d.id_pesanan = 101"
        ),
    ),
    (
        "Hitung total nilai belanja kotor (jumlah dikali harga satuan) untuk setiap id pesanan.",
        "SELECT id_pesanan, SUM(jumlah * harga_satuan) FROM detail_pesanan GROUP BY id_pesanan",
    ),
    (
        (
            "Hitung total nilai belanja kotor dari pesanan berstatus 'Selesai' "
            "untuk setiap kota pelanggan."
        ),
        (
            "SELECT pl.kota, SUM(d.jumlah * d.harga_satuan) "
            "FROM pelanggan AS pl "
            "JOIN pesanan AS p ON pl.id_pelanggan = p.id_pelanggan "
            "JOIN detail_pesanan AS d ON p.id_pesanan = d.id_pesanan "
            "WHERE p.status = 'Selesai' AND pl.kota IS NOT NULL "
            "GROUP BY pl.kota"
        ),
    ),
    (
        (
            "Hitung total eksemplar terjual untuk setiap kategori buku "
            "pada pesanan berstatus 'Selesai'."
        ),
        (
            "SELECT k.nama_kategori, SUM(d.jumlah) "
            "FROM kategori AS k "
            "JOIN buku AS b ON k.id_kategori = b.id_kategori "
            "JOIN detail_pesanan AS d ON b.id_buku = d.id_buku "
            "JOIN pesanan AS p ON d.id_pesanan = p.id_pesanan "
            "WHERE p.status = 'Selesai' "
            "GROUP BY k.nama_kategori"
        ),
    ),
    (
        (
            "Tampilkan nama pelanggan dan judul buku yang pernah mereka beli "
            "dengan metode bayar 'Kartu Kredit'."
        ),
        (
            "SELECT pl.nama, b.judul "
            "FROM pelanggan AS pl "
            "JOIN pesanan AS p ON pl.id_pelanggan = p.id_pelanggan "
            "JOIN detail_pesanan AS d ON p.id_pesanan = d.id_pesanan "
            "JOIN buku AS b ON d.id_buku = b.id_buku "
            "WHERE p.metode_bayar = 'Kartu Kredit'"
        ),
    ),
    # --- ORDER BY & LIMIT (33-38) ---
    (
        "Tampilkan 3 buku dengan harga paling mahal diurutkan dari yang termahal.",
        "SELECT judul, harga FROM buku ORDER BY harga DESC LIMIT 3",
    ),
    (
        "Sebutkan 5 buku dengan stok terbanyak diurutkan dari stok terbesar.",
        "SELECT judul, stok FROM buku ORDER BY stok DESC LIMIT 5",
    ),
    (
        "Tampilkan daftar pelanggan diurutkan berdasarkan tanggal daftar paling awal.",
        "SELECT nama, tanggal_daftar FROM pelanggan ORDER BY tanggal_daftar ASC",
    ),
    (
        "Buku apa yang paling banyak terjual (total jumlah terbanyak di detail pesanan)?",
        (
            "SELECT b.judul, SUM(d.jumlah) AS total_terjual "
            "FROM buku AS b JOIN detail_pesanan AS d ON b.id_buku = d.id_buku "
            "GROUP BY b.id_buku, b.judul "
            "ORDER BY total_terjual DESC, b.judul ASC LIMIT 1"
        ),
    ),
    (
        (
            "Siapa pelanggan dengan total nilai belanja kotor tertinggi "
            "pada pesanan berstatus 'Selesai'?"
        ),
        (
            "SELECT pl.nama, SUM(d.jumlah * d.harga_satuan) AS total_belanja "
            "FROM pelanggan AS pl "
            "JOIN pesanan AS p ON pl.id_pelanggan = p.id_pelanggan "
            "JOIN detail_pesanan AS d ON p.id_pesanan = d.id_pesanan "
            "WHERE p.status = 'Selesai' "
            "GROUP BY pl.id_pelanggan, pl.nama "
            "ORDER BY total_belanja DESC LIMIT 1"
        ),
    ),
    (
        "Kategori mana yang memiliki rata-rata harga buku tertinggi?",
        (
            "SELECT k.nama_kategori, AVG(b.harga) AS rata_harga "
            "FROM kategori AS k JOIN buku AS b ON k.id_kategori = b.id_kategori "
            "GROUP BY k.id_kategori, k.nama_kategori "
            "ORDER BY rata_harga DESC LIMIT 1"
        ),
    ),
    # --- Nested subqueries, NOT IN, Correlated subqueries, CTEs (39-46) ---
    (
        "Tampilkan judul buku yang harganya di atas rata-rata harga semua buku.",
        "SELECT judul FROM buku WHERE harga > (SELECT AVG(harga) FROM buku)",
    ),
    (
        "Siapa saja pelanggan yang belum pernah membuat pesanan sama sekali?",
        "SELECT nama FROM pelanggan WHERE id_pelanggan NOT IN (SELECT id_pelanggan FROM pesanan)",
    ),
    (
        "Sebutkan judul buku yang belum pernah dipesan di tabel detail pesanan.",
        "SELECT judul FROM buku WHERE id_buku NOT IN (SELECT id_buku FROM detail_pesanan)",
    ),
    (
        "Tampilkan judul buku dengan harga tertinggi di masing-masing kategorinya.",
        (
            "SELECT b.judul, b.harga FROM buku AS b "
            "WHERE b.harga = ("
            "SELECT MAX(b2.harga) FROM buku AS b2 WHERE b2.id_kategori = b.id_kategori"
            ")"
        ),
    ),
    (
        (
            "Tampilkan nama pelanggan yang jumlah pesanannya lebih dari "
            "rata-rata jumlah pesanan per pelanggan yang memesan."
        ),
        (
            "WITH jumlah_per_pelanggan AS ("
            "  SELECT id_pelanggan, COUNT(*) AS cnt FROM pesanan GROUP BY id_pelanggan"
            ") "
            "SELECT pl.nama FROM pelanggan AS pl "
            "JOIN jumlah_per_pelanggan AS j ON pl.id_pelanggan = j.id_pelanggan "
            "WHERE j.cnt > (SELECT AVG(cnt) FROM jumlah_per_pelanggan)"
        ),
    ),
    (
        "Tampilkan id pesanan yang total nilai kotornya melebihi 300000.",
        (
            "WITH total_pesanan AS ("
            "  SELECT id_pesanan, SUM(jumlah * harga_satuan) AS total "
            "  FROM detail_pesanan GROUP BY id_pesanan"
            ") "
            "SELECT id_pesanan, total FROM total_pesanan WHERE total > 300000"
        ),
    ),
    (
        "Berapa total pendapatan bersih (setelah diskon) dari semua pesanan berstatus 'Selesai'?",
        (
            "WITH subtotal AS ("
            "  SELECT id_pesanan, SUM(jumlah * harga_satuan) AS nilai "
            "  FROM detail_pesanan GROUP BY id_pesanan"
            ") "
            "SELECT SUM(s.nilai * (1.0 - COALESCE(p.diskon_persen, 0.0) / 100.0)) "
            "FROM pesanan AS p JOIN subtotal AS s ON p.id_pesanan = s.id_pesanan "
            "WHERE p.status = 'Selesai'"
        ),
    ),
    (
        "Sebutkan kategori yang seluruh bukunya masih memiliki stok lebih dari 0.",
        (
            "SELECT nama_kategori FROM kategori "
            "WHERE id_kategori NOT IN (SELECT id_kategori FROM buku WHERE stok = 0)"
        ),
    ),
    # --- Set operations: UNION, INTERSECT, EXCEPT (47-50) ---
    (
        "Gabungkan nama pelanggan dari Jakarta dan nama pelanggan dari Bandung.",
        (
            "SELECT nama FROM pelanggan WHERE kota = 'Jakarta' "
            "UNION "
            "SELECT nama FROM pelanggan WHERE kota = 'Bandung'"
        ),
    ),
    (
        (
            "Tampilkan id pelanggan yang pernah membayar dengan 'Transfer' "
            "sekaligus pernah membayar dengan 'QRIS'."
        ),
        (
            "SELECT id_pelanggan FROM pesanan WHERE metode_bayar = 'Transfer' "
            "INTERSECT "
            "SELECT id_pelanggan FROM pesanan WHERE metode_bayar = 'QRIS'"
        ),
    ),
    (
        (
            "Tampilkan id pelanggan yang pernah memesan dengan 'Transfer' "
            "tetapi tidak pernah memesan dengan 'Kartu Kredit'."
        ),
        (
            "SELECT id_pelanggan FROM pesanan WHERE metode_bayar = 'Transfer' "
            "EXCEPT "
            "SELECT id_pelanggan FROM pesanan WHERE metode_bayar = 'Kartu Kredit'"
        ),
    ),
    (
        (
            "Tampilkan semua penulis buku Teknologi digabung dengan "
            "semua penulis buku Sejarah tanpa duplikat."
        ),
        (
            "SELECT b.penulis FROM buku AS b JOIN kategori AS k ON b.id_kategori = k.id_kategori "
            "WHERE k.nama_kategori = 'Teknologi' "
            "UNION "
            "SELECT b.penulis FROM buku AS b JOIN kategori AS k ON b.id_kategori = k.id_kategori "
            "WHERE k.nama_kategori = 'Sejarah'"
        ),
    ),
)


def create_ood_sqlite_database(sqlite_root: Path) -> Path:
    """Create the deterministic non-Spider `toko_buku_nusantara.sqlite` database."""
    db_dir = sqlite_root / OOD_DB_ID
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / f"{OOD_DB_ID}.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(_SCHEMA_AND_SEED_SQL)
        conn.commit()
    finally:
        conn.close()
    return db_path


def build_ood_benchmark(
    output_dir: Path,
    max_seq_length: int = 4096,
    sample_values_per_column: int = 3,
) -> tuple[Path, list[dict[str, Any]]]:
    """Build the OOD SQLite DB and 50-row Parquet/JSON evaluation dataset (PRD §12)."""
    sqlite_root = output_dir / "database"
    db_path = create_ood_sqlite_database(sqlite_root)
    schema = introspect_sqlite_schema(
        db_path, db_id=OOD_DB_ID, sample_values_per_column=sample_values_per_column
    )

    rows: list[dict[str, Any]] = []
    for idx, (question, gold_sql) in enumerate(OOD_QUESTIONS_50, start=1):
        retrieval = retrieve_and_fit_schema(
            schema=schema,
            question=question,
            max_schema_tokens=max_seq_length - 768,
            initial_samples_per_column=sample_values_per_column,
            protected_sql=gold_sql,
        )
        messages = build_chat_messages(question, retrieval.ddl, OOD_DB_ID)
        rows.append(
            {
                "row_id": f"ood_{idx:03d}",
                "db_id": OOD_DB_ID,
                "question": question,
                "query": gold_sql,
                "difficulty": classify_sql_difficulty(gold_sql),
                "schema_ddl": retrieval.ddl,
                "messages_json": json.dumps(messages, ensure_ascii=False),
                "sft_target": format_sft_target(gold_sql),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output_dir / "ood_50.parquet")
    (output_dir / "ood_50.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return sqlite_root, rows

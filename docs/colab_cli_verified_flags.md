# Verified `google-colab-cli` Flags (Fase 0)

Terverifikasi langsung melalui `colab <command> --help` di WSL2 Debian (`google-colab-cli==0.8.1`, dipasang via `uv tool install google-colab-cli`).

## Perintah Utama & Flag Terverifikasi

- `colab new -s <name> --gpu <T4|L4|G4|H100|A100> [--high-mem]`
- `colab drivemount -s <name> [path]` (default path: `/content/drive`; **interaktif manusia**)
- `colab auth -s <name>` (autentikasi Google di VM; **interaktif manusia**)
- `colab upload -s <name> <local_path> <remote_path>`
- `colab download -s <name> <remote_path> <local_path>`
- `colab exec -s <name> -f <script.py> [--timeout <float>] [--env KEY=VALUE]`
  - **Catatan penting**: default `--timeout` adalah `30.0` detik tanpa output (*idle timeout*, bukan total runtime). Gunakan `--timeout 0` untuk job panjang atau timeout besar + heartbeat stdout berkala.
  - `--env KEY=VALUE` dapat diulang untuk mengirim env var (seperti `HF_TOKEN`) saat runtime tanpa pernah menyimpannya di kode, log, atau arsip.
  - **Penting (`--env` prepend)**: `colab exec --env` menyisipkan `import os; os.environ[...] = ...` di baris paling atas skrip sebelum eksekusi. Oleh karena itu, seluruh file `scripts/colab/*.py` **dilarang** memakai `from __future__ import annotations` (dijaga oleh unit test di `tests/unit/test_architecture.py`).
- `colab log -s <name> -o <file.md|.txt|.ipynb|.jsonl> [-n <lines>] [-t <event_type>]`
- `colab stop -s <name>` (atau `--all`)
- `colab sessions` (daftar sesi aktif; catatan: bukan `colab list`)
- `colab status -s <name>`
- `colab usage` (cek saldo & laju compute unit akun)
- `colab whoami` (cek identitas email, scopes, dan expiry token aktif)
- `colab run [--gpu A100] [--keep] [-s <name>] <script.py>` (one-shot: `new` + `exec` + otomatis `stop`)
- `colab logout` (bersihkan token OAuth2 lokal)

## Catatan Autentikasi CLI (Terverifikasi dari `colab skill`)

- `colab` mendukung dua mode global `--auth={oauth2,adc}` (default `oauth2`):
  - **OAuth2 (`oauth2`)**: perintah pertama seperti `colab usage` atau `colab sessions` memicu alur login browser Google sekali (interaktif manusia).
  - **ADC (`--auth=adc`)**: memakai `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`.
- Jangan tertukar dengan `colab auth -s <name>`: subcommand `colab auth` adalah untuk kredensial GCP di dalam VM remote (BigQuery/GCS), bukan login CLI lokal.
- `colab drivemount -s <name>` bersifat interaktif TTY dan harus dijalankan oleh manusia di terminal WSL.
- **WSL2 Debian minimal (headless)**:
  - Pasang dengan `uv tool install --python 3.12 --with keyrings.alt google-colab-cli` dan konfigurasi `~/.config/python_keyring/keyringrc.cfg` (`chmod 600`) ke `keyrings.alt.file.PlaintextKeyring` agar token OAuth2 tersimpan antar perintah (tanpa ini, `keyring.backends.fail.Keyring` menyebabkan login berulang).
  - Bila `/etc/ssl/certs/ca-certificates.crt` belum ada, `Makefile` mengekspor `SSL_CERT_FILE` dan `REQUESTS_CA_BUNDLE` ke `certifi.where()` secara otomatis.
- **Catatan Kapasitas GPU (Fase 0)**:
  - Akun Colab Pro terverifikasi mendukung `eligibleGpus: ["G4", "A100", "L4", "T4"]` (`H100` tidak tersedia di tier ini).
  - Bila `colab new --gpu A100` atau `L4` mengembalikan HTTP `503` pada `POST /tun/m/assign` (kapasitas sementara penuh atau ToS tier baru di web UI), hindari loop retry agresif; uji `T4` atau buka `https://colab.research.google.com/` sekali di browser untuk mengecek ketersediaan `A100`/`L4`.

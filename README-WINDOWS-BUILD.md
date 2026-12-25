# AXIRO Studio v1.0.1 — Windows-Only Installer Compiler (`.exe` & `.msi`)

Paket ini dikonfigurasi **khusus platform Windows 10/11 (x64)** untuk mengompilasi **AXIRO Studio** (termasuk perbaikan PSO/DE $10^6$-D *overflow* dan eksekusi *async* non-blocking) menjadi:
1. **`AXIRO Studio_1.0.1_x64-setup.exe`** — Installer standar Windows (NSIS + kompresi LZMA, ~5–8 MB).
2. **`AXIRO Studio_1.0.1_x64_en-US.msi`** — Microsoft Windows Installer (WiX Toolset, cocok untuk distribusi kampus/enterprise).
3. **`AXIRO-Studio-Portable.exe`** — Versi *standalone* tanpa instalasi.
4. **`axiro-cli.exe`** — Compiler & Runtime CLI AXIRO native Windows.

---

## Cara 1: Build Instan di Windows (1-Klik)

1. Pastikan **Rust** (`winget install --id Rustlang.Rustup -e`) dan **Visual Studio C++ Build Tools** (*Desktop development with C++*) terpasang di Windows Anda.
2. Ekstrak `axiro-studio-windows-compiler-v1.0.1.zip`.
3. Klik ganda **`BUILD_WINDOWS_INSTALLER.bat`** lalu pilih menu:
   - `1` = Build **`.exe` (NSIS) + `.msi` (WiX)** sekaligus (kompatibel di semua PC Windows 10/11 x64).
   - `2` = Hanya **`.exe`** (NSIS).
   - `3` = Hanya **`.msi`** (WiX).
   - `4` = Keduanya + optimasi **Native AVX2 + Cranelift JIT**.
   - `5` = Keduanya + **Native NVIDIA CUDA FP64**.
4. Setelah selesai, folder **`dist-windows\`** akan terbuka otomatis berisi seluruh file `.exe` dan `.msi` siap distribusi.

### Alternatif via PowerShell Langsung
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\build-windows-installer.ps1 -Target both -Mode portable
```

---

## Cara 2: Build Otomatis di Cloud via GitHub Actions (Tanpa Setup Lokal)

Jika tidak ingin membebani laptop saat kompilasi:
1. Unggah isi folder ini ke repositori GitHub Anda.
2. Buka tab **Actions** → pilih workflow **`Build AXIRO Studio Windows Installer (.exe & .msi)`** → klik **Run workflow**.
3. Unduh hasil kompilasi (`.exe` dan `.msi`) langsung dari bagian **Artifacts** (`AXIRO-Studio-Windows-x64-Installers`).

---

## Catatan Kustomisasi Windows-Only (`axiro-studio/src-tauri/tauri.conf.json`)

- **Asosiasi File `.axr`:** Installer otomatis mendaftarkan ekstensi `.axr` (*AXIRO Source File*) ke Windows agar bisa dibuka langsung di AXIRO Studio.
- **Mode WebView2 Offline (Opsional):** Secara default installer memakai `downloadBootstrapper` agar ukuran file tetap kecil (~5–8 MB, Windows 11 sudah membawa WebView2 bawaan). Jika ingin installer 100% *offline* untuk Windows 10 lama, ubah `"type": "downloadBootstrapper"` menjadi `"type": "offlineInstaller"` di `src-tauri/tauri.conf.json`.

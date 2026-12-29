# AXIRO v1.0.1

**A**lgebraic e**X**act **I**ntelligence in **R**ust and **O**ptimization. Script extension: `.axr` (legacy `.ax` files remain supported).

**License:** MIT License (AXIRO, AXIRO Engine, and AXIRO Studio — see `LICENSE`).

**Developer:** Assoc. Prof. Dr. Eng. Ir. Muhammad Abdillah, S.T., M.T., IPM, ASEAN Eng. — Electrical Engineering Study Program, Universitas Pertamina

## What's New in 1.0.1

| Area | Details |
|---|---|
| Solvers Catalog | Built-in `axiro-solver` + 246 external optimization engines & interfaces (including the full FelooPy Engines catalog). Zero third-party binaries bundled; users install open-source solvers on demand (conda-forge / isolated PyPI) or download commercial solvers directly under their own license |
| AI Chat Assistant | Multi-turn interactive AI chatbox (press **Enter** to send) supporting Local AI (Ollama, LM Studio / vLLM / llama.cpp) and commercial APIs: Google Gemini, OpenAI GPT, Anthropic Claude, and xAI Grok |
| 3D Engineering Simulations | Dedicated editable `simulations_3d/` folder (all in English) with Damped Pendulum, Ball-on-Plate (PID/LQR/MPC), Inverted Pendulum on Cart, Rotary Inverted Pendulum (Furuta), 3D Quadcopter Flight Control, and Double Pendulum — swap or design your own `.axr` systems |
| License | Unified **MIT License** across AXIRO, AXIRO Engine, and AXIRO Studio |
| Figures | `axiro-plot` engine: multi-figure scripts, journal presets, vector SVG/PDF, PNG up to 1200 dpi |
| Solver Pipeline | Offline Profiler, Router, Solver, QA Gate, Report (with IIS conflicts), and Check & Repair |
| `assist` | Susun, jalankan, dan periksa program dari kalimat; memakai model bahasa milik pengguna |
| Array | Jumlah dimensi tidak dibatasi, irisan `a[:, 2, 0..5]`, membesar sendiri |
| Kendali dan sistem tenaga | Diagram blok Laplace; kendali linear, robust, prediktif, nonlinear, identifikasi, dan cerdas; sistem tenaga listrik, serta fungsi nonlinear, LMI, satuan, titik awal, dan callback di blok `model` |
| Perbaikan | `randn` sebelumnya tidak menghasilkan sebaran normal baku; sekarang benar, sehingga angka acak dari benih yang sama berubah |

## Pembaruan 24 Desember 2026: sintaks berindeks, hemat memori, kode mesin

Panduan lengkap: `docs/Tutorial_AXIRO_v1.0.1.docx` (juga PDF).

```
table unit                       // satu tabel menggantikan banyak baris deklarasi
    Pmin  Pmax  b
    100   400   12.5
    50    250   14.0
end
f(x) = x^2 * sin(x)              // rumus; diff(f, "x") menurunkannya
A[i < n, j < m] = i + 2 * j      // array dari rumus elemennya
s = sum[i < n | x[i] > 0] x[i]^2 // penjumlahan berindeks dengan syarat

model UC                         // sama susunannya dengan di paper
    g in unit
    t in jam
    var P[g, t] in 0..Pmax[g], u[g, t] binary
    min sum[g, t] b[g] P[g, t]
    imbang[t]:   sum[g] P[g, t] = D[t]
    batas[g, t]: Pmin[g] u[g, t] ≤ P[g, t] ≤ Pmax[g] u[g, t]
end
```

- **Memori:** variabel dan argumen fungsi berbagi isi sampai salah satunya diubah; `d = a * b + c * a` tidak membuat larik antara; pemakaian terakhir sebuah variabel memindahkan isinya.
- **Kecepatan:** perulangan angka diterjemahkan ke kode mesin, perulangan terdalam memakai instruksi vektor, dan baris yang saling bebas dibagi ke semua inti.
- **Fungsi baru:** `place dlqr dlyap ctrb obsv kalman kalman_step tf2ss step_response step_info freq_response margins`, `linreg logreg knn split_data accuracy confusion rmse r2_score`, `sec csc cot asinh acosh atanh deg rad`, `unit angle project outer`.
- Program lama tetap berjalan. Jumlah dan rerata larik di atas 4096 elemen kini dihitung per bagian, jadi digit terakhirnya dapat berbeda.

## Contoh: tuning regularisasi sebagai masalah bi-level

```
model TuningRidge
    upper
        var lam[6] in -6..5
        min mse(Xva @ w, yva)                          // galat validasi
    lower
        var w[6]
        min sumsq(Xtr @ w - ytr) + sum(exp(lam) * w^2) // pelatihan
end

s = solve(TuningRidge)
print(s.status)
print(s.w)
```

Variabel AXIRO biasa (`Xva`, `yva`, ...) langsung bisa dipakai di dalam model. Nilainya diambil saat blok `model` dijalankan.

## Menyusun program dari kalimat: `assist`

```
r = assist("Hitung penjadwalan 3 pembangkit untuk beban di data.csv dan tampilkan biayanya", ["data.csv"])
print(r.status)      // done | unverified | failed
print(r.output)
```

Dari baris perintah: `axiro assist "tujuan" --data data.csv --out hasil.axr`

- Memerlukan model bahasa. Bawaannya Ollama di komputer ini: `ollama pull qwen2.5-coder`. Ganti model: `axiro assist --model NAMA`.
- Layanan daring hanya dipakai bila alamatnya diisi sendiri (`--url https://.../v1`, kunci lewat variabel `AXIRO_API_KEY`). Tujuan, kode, keluaran, dan tiga baris pertama berkas data lalu dikirim ke sana. Setiap kali berjalan, keluaran menyebut model dan tempatnya.
- Program buatannya hanya boleh membaca dan menulis di folder `axiro_assist/run_NNN`, tanpa jaringan, Modbus, atau solver luar, dan dihentikan bila lebih dari 60 detik. Berkas yang sudah ada tidak pernah ditimpa.
- `done` berarti program berjalan dan disetujui pemeriksa; itu bukan bukti bahwa jawabannya benar. Periksa sebelum dipakai.

## Menjalankan

```powershell
cd axiro-lang
cargo run --release -- run examples/04_ai_ml_bilevel/20_ml_bilevel_hyperparameter.axr
```

Installer AXIRO Studio untuk Windows: klik ganda `BUILD_WINDOWS_INSTALLER.bat` (lihat `README-WINDOWS-BUILD.md`).

| Contoh baru | Isi |
|---|---|
| `20_ml_bilevel_hyperparameter.axr` | ML bi-level: regularisasi per fitur |
| `21_hybrid_ai_neural_milp.axr` | Latih jaringan ReLU, lalu cari input terbaik secara global |
| `22_dl_bilevel_ridge_head.axr` | DL bi-level: lapisan keluaran selalu optimal, gradien implisit |
| `23_ml_trilevel_data_poisoning.axr` | ML tri-level: bertahan - menyerang - melatih ulang |
| `30_gambar_jurnal.axr` | Enam gambar siap jurnal |
| `31_pilih_solver.axr` | Analisis model dan pemilihan solver |
| `32_array_n_dimensi.axr` | Array 3, 4, sampai 7 dimensi |
| `35_himpunan_dan_indeks.axr` | Himpunan bernama, pasangan (tuple), tabel data, harga bayangan |
| `36_komitmen_unit_indeks.axr` | Jadwal pembangkit dengan indeks unit dan jam |
| `37_model_tahan_salah.axr` | Logika, kendala lunak, model tak layak, beberapa solusi terbaik |

## Matematika, sintaks, dan real-time

Fungsi matematika ditulis sebagai teks; parameter opsional di akhir: `["k", 2]`. Daftar lengkap: `print(math_help())`, atau `math_help("matriks")` untuk mencari.

| Bidang | Fungsi utama |
|---|---|
| Kalkulus | `diff integral integrate integrate2 limit taylor gradient hessian jacobian divergence curl laplacian simplify expand latex` |
| Aljabar | `linsolve inv det rank eig eigh svd qr lu chol pinv expm rref null_space roots solve_eq solve_system fit_poly` |
| Persamaan diferensial | `solve_ode solve_ode_stiff bvp pde1d wave1d poisson2d` |
| Optimasi, regresi | `minimize` (kendala sebagai teks), `minimize_with`, `minimize_global`, `curve_fit`, dan blok `model` |
| ML/DL | `softmax cross_entropy adam_step onehot pca kmeans`; `param()` kini mendukung `* / ^`, `tanh exp log sqrt sum mean` dan penyiaran |
| Kendali, industri | `lqr c2d lyap pid_step rt_start rt_wait rt_stats modbus_read modbus_write` |

Variabel dibuat dengan mengisinya: `x = 5`. Kata `let` boleh ditulis, tidak wajib; program lama tetap berjalan sama. Nama yang diisi tetapi tidak pernah dipakai, dan mirip nama lain, diberi peringatan salah ketik.

Sintaks: `[1, 2; 3, 4]`, `x[i]`, `A[i, j] = v`, `x[a..b]`, `x^2`, `else if`, `& | !`, `break`, `continue`, `print(a, b)`. Indeks mulai dari 0. Spasi di sekitar operator tidak wajib. Galat menyebut berkas dan nomor baris.

Batasan yang perlu diketahui:

- `minimize` memberi optimum **lokal**; status `inaccurate` berarti jangan dipakai. Untuk optimum global pakai blok `model`.
- `integral` tidak menemukan semua antiturunan; bila gagal ia berkata demikian, tidak menebak.
- Fungsi pengguna (`func`) belum bisa diberikan sebagai argumen ke `solve_ode`, `minimize`, dan sejenisnya; pakai ekspresi teks.
- `bvp`, `pde1d`, `wave1d`, `poisson2d` berorde dua: periksa dengan grid yang lebih halus.
- `rt_*` adalah real-time **lunak**. Windows tidak menjamin batas waktu; jangan jadikan satu-satunya pengaman mesin.
- Modbus TCP tidak terenkripsi; `modbus_write` langsung mengubah perangkat.

### Ejaan

Ejaan lama tetap berjalan dan memberi program yang sama persis. Ubah satu folder sekaligus: `axiro convert folder_lama folder_baru`.

| Ejaan AXIRO | Ejaan lama |
|---|---|
| `func luas(p, l)` | `fn luas(p, l)` |
| `for i in 0..n` | `for i from 0 until n` |
| `else if`, `break`, `continue` | `orif`, `stop`, `skip` |
| `x[last]` | `x[end]` |
| `func init(this, x)`, `this.x`, `base().init(x)` | `fn __init__(self, x)`, `self.x`, `super().__init__(x)` |
| `on_add`, `on_str`, ... | `__add__`, `__str__`, ... |
| `@field`, `@nama.change`, `@shared`, `@plain` | `@property`, `@nama.setter`, `@classmethod`, `@staticmethod` |
| `spread`, `solve_ode`, `solve_ode_stiff` | `linspace`, `ode45`, `ode_stiff` |
| `join_cols`, `join_rows`, `identity`, `fit_poly`, `eval_poly` | `hcat`, `vcat`, `eye`, `polyfit`, `polyval` |

### Array N-dimensi

```
x = zeros(3, 4, 5, 6)       // jumlah dimensi tidak dibatasi
x[2, 3, 4, 5] = 1               // satu indeks per dimensi, mulai dari 0
m = x[2, :, :, 0..3]        // irisan; `end` = indeks terakhir
x[5, 0, 0, 0] = 1               // di luar ukuran: array membesar sendiri, sisanya nol
```

`shape numel ndims cat squeeze save_array load_array reshape permute take put stack sum_axis mean_axis max_axis min_axis`. Operator `+ - * /`, fungsi elemen, dan `@` (per lapisan) berlaku untuk dimensi berapa pun. Ukuran hanya dibatasi memori: 8 bita per elemen. Aljabar linear (`inv`, `eig`, ...), `param()`, `save_csv`, dan bentuk matriks di blok `model` tetap memakai matriks 2 dimensi; untuk indeks tanpa batas di blok `model`, pakai `set` (lihat di bawah).

### Gambar: blok `figure`

```
figure "Respons tegangan"
    look "paper"                 // paper | classic | soft | dark | gray
    size 88, 62                  // mm, ukuran cetak
    line t, y, label="Usulan", color="blue", width=1.4, dash="--"
    xaxis "Waktu (s)", min=0, max=10
    yaxis "V_{bus} (pu)"         // x^2, x_{i}, \alpha didukung
    legend "bottom right"
end
```

- Data: `line points bars area steps stems errors band stack hist box violin heat contour surface arrows pie hline vline note`.
- Khusus: `pareto converge spectrum bode`, sumbu kedua `y2axis`, gambar sisipan `inset`, huruf panel `tags`, sumbu bersama `share`.
- Ukuran jurnal: `size "ieee1"`, `ieee2 elsevier1 elsevier15 elsevier2 springer1 springer2 nature1 nature2 slide`.
- Tampilan: `panel baris, kolom, nomor`, `xaxis yaxis zaxis` (`min max log ticks`), `legend grid frame font size look title`.
- Di Studio: **Edit figure** untuk mengubah judul, huruf, garis, warna, grid, bingkai, legenda; roda tetikus untuk zoom; **Undock** untuk jendela sendiri.
- Ekspor SVG dan PDF (vektor), PNG 150-1200 dpi. Huruf diekspor sebagai bentuk, jadi tampilannya sama di semua komputer.
- Banyak gambar sekaligus: **Export all** di Studio, atau `axiro plot skrip.axr --format pdf`.
- Suntingan di jendela utama bertahan saat skrip dijalankan ulang selama Studio terbuka, tetapi tidak ditulis ke skrip. `plot("nama", x, y)` tetap berlaku.

Contoh: `examples/03_scientific_plots`.

### Simulasi 3D yang bergerak: blok `scene`

Model bergerak, angka berubah, dan grafik respons tumbuh selama program berjalan, sampai `t = run` atau tombol Stop. Gambar 3D dibuat mesin AXIRO sendiri (`crates/axiro-scene`, Rust, tanpa pustaka 3D luar), jadi tidak bergantung pada kartu grafis.

```
scene "Bola jatuh"
    ball "bola", r=0.1, at=[0, 0, 2], color="orange"
    ground size=4
    chart "Tinggi", series=["z"], y="m"
    run 10                       // detik; run inf = sampai Stop
end
t = 0
z = 2
v = 0
dt = 0.002
while running(t)
    v = v - 9.81 * dt
    z = z + v * dt
    if z < 0.1
        z = 0.1
        v = -0.8 * v
    end
    t = t + dt
    move("bola", [0, 0, z])
    show("tinggi", z, "m")
    trace("Tinggi/z", z)
end
```

| Di blok `scene` | Arti |
| --- | --- |
| `box "n", size=[x, y, z], round=`, `ball "n", r=`, `capsule "n", r=, top=, h=, flat=`, `tube "n", r=, h=`, `cone`, `ring`, `path`, `ground` | benda; `at=[x, y, z]`, `color=`, `on="induk"` (ikut bergerak bersama induknya), `trail=2` (jejak 2 detik) |
| `shine=0.6`, `metal=0.5` | bahan mengilap (plastik, kaca gelap) dan logam, 0 sampai 1; pantulan langit dihitung tiap titik |
| `view "PID"` | satu pandangan terpisah; semua benda digandakan, dipanggil `"PID/bola"` |
| `camera [arah, tinggi, jarak], look=[x, y, z], follow="n"` | kamera awal; `follow` membuat kamera berjalan bersama benda itu |
| `chart "nama", series=[...], y="satuan", min=, max=, window=` | grafik langsung |
| `run 20`, `run inf` | lama simulasi |

| Di dalam perulangan | Arti |
| --- | --- |
| `running(t)` | benar selama simulasi berjalan; sekaligus menyamakan dengan waktu nyata |
| `move(n, [x, y, z])`, `turn(n, [rx, ry, rz])` | letak dan putaran (derajat) |
| `link(n, p1, p2)`, `paint(n, warna)` | batang antara dua titik, ganti warna |
| `resize(n, [kx, ky, kz])` | ubah ukuran benda saat berjalan, sebagai pengali terhadap ukuran di blok `scene` |
| `show(n, nilai, satuan)`, `trace("grafik/garis", nilai)` | angka dan grafik langsung |
| `k = knob(n, awal, min, max)` | penggeser yang dapat diubah saat berjalan |

### Robot dan benda tegar: `robot`

Dinamika, tumbukan, dan linearisasi dihitung [MuJoCo](https://github.com/google-deepmind/mujoco) 3.3.7 (Apache-2.0). MuJoCo tidak dibagikan bersama AXIRO; pasang sekali dengan `install_solver("mujoco")` (Windows dan Linux 64-bit). Model berupa berkas MJCF/URDF, atau teks MJCF yang disusun program dari hasil optimasi.

```
install_solver("mujoco")
info = robot_load("h", "axiro_humanoid.xml")   // .nq .nv .nu .dt .mass .dofs .actuators .umin .umax
scene "Robot"
    robot "h"                            // bentuk diambil dari model
    run 10
end
t = 0
while running(t)
    t = robot_step("h", zeros(info.nu, 1))
    robot_draw()
end
```

| Fungsi | Arti |
| --- | --- |
| `robot_state(n)` | `.q .v .u .f .tau .t .contacts` |
| `robot_set(n, q, v)`, `robot_reset(n, pose)` | tetapkan keadaan, atau pose bawaan model (mulai dari 0) |
| `robot_step(n, u, langkah)`, `robot_control(n, u)` | maju dengan sinyal motor `u` |
| `robot_push(n, badan, [fx, fy, fz])` | gaya luar (N), berlaku sampai diubah |
| `robot_linear(n)` | `.A .B` diskret di sekitar keadaan sekarang, untuk `dlqr` |
| `robot_hold(n, q)`, `robot_moment(n)` | gaya umum untuk menahan pose; matriks motor ke sendi |
| `robot_diff(n, q1, q2)`, `robot_add(n, q, dq)` | selisih dan penjumlahan pose yang benar untuk putaran |
| `robot_jac(n, badan [, "com" atau "turn"])`, `robot_body`, `robot_com` | Jacobian dan letak badan atau pusat massa |

Memuat ulang nama yang sama mengganti modelnya; ukuran pada gambar ikut berubah asalkan susunan bagiannya sama. Bentuk mesh (STL/OBJ) sudah dihitung MuJoCo tetapi belum digambar.

Untuk `simulations_3d/axiro_humanoid.xml` (humanoid AXIRO, 27 derajat kebebasan, MIT, ditulis oleh `tools/humanoid_model.py`), `robot "h", look="axiro", color="#0284c7"` memakai rupa robot AXIRO (contoh 07 dan 08) dengan warna aksen pilihan. Ini hanya gambar; fisikanya tidak berubah.

Contoh: `simulations_3d/09_humanoid_mujoco_lqr.axr`, `10_quadrotor_design_optimization.axr`, dan `11_transformer_design_fem.axr`.

Di Studio: seret untuk memutar, roda untuk memperbesar, klik kanan untuk menggeser, slider waktu untuk melihat ulang. Pause, Stop, kecepatan, dan lama simulasi ada di bawah gambar. Menu Save menyimpan GIF, PNG, atau CSV. Tanpa Studio: `axiro sim berkas.axr --out gerak.gif`.

Contoh: `05_3d_simulations/01_damped_pendulum.axr` dan `02_ball_on_plate_pid_lqr_mpc.axr` (tanpa kendali, PID, LQR, dan MPC berdampingan). Hasil perbandingannya berlaku untuk model dan penalaan di contoh itu, bukan bukti umum bahwa satu pengendali selalu lebih baik.

### Robot humanoid (3D yang bergerak menurut waktu)

| Contoh di `05_3d_simulations` | Yang dihitung | Batasnya |
| --- | --- | --- |
| `07_humanoid_balance_lqr_lqg.axr` | Dinamika nonlinear tiga batang (pergelangan kaki, lutut, pinggul). LQR membaca keadaan sebenarnya; LQG hanya membaca sudut sendi berderau lewat penapis Kalman. Dorongan, batas torsi, dan titik tekan telapak sama untuk keduanya | Gerak maju-mundur saja, telapak diam di lantai, lengan dan kepala menyatu dengan badan |
| `08_humanoid_walking_lqg.axr` | Berjalan 22 langkah: rencana telapak dan ZMP, gerak pusat massa model bandul terbalik linear, LQG melacak rencana, kinematika balik tungkai | Lantai datar, letak langkah tetap, massa tungkai diabaikan, ayunan lengan hanya hiasan |

Penggeser dorongan dapat diubah saat berjalan. Dorongan yang terlalu kuat menjatuhkan robot, karena titik tekan tidak bisa keluar dari telapak.

### Angka acak

`randn(b, k)` memberi angka baru pada setiap panggilan. Program yang sama selalu memberi hasil yang sama; `seed(n)` memilih urutan lain. Sebelumnya setiap panggilan `randn` mengembalikan angka yang sama persis, sehingga derau di dalam perulangan tidak benar-benar acak. `rand_normal`, `rand_uniform`, dan `randn_seed` tetap memakai benih yang ditulis.

### Memeriksa ulang ketelitian

`cargo test --release` di `axiro-lang` menjalankan uji mesin. `tools/validasi` berisi pembanding acak terhadap pustaka lain, supaya orang lain dapat mengulang hasilnya: `model_himpunan_vs_scipy.py` dan `diagram_laplace_vs_numpy.py`. Rentang benih ditulis sebagai argumen.

## Sintaks `model`

```
model Nama
    var x in 0..10          // skalar berbatas      var w[5]  var W[3, 4]
    var z[8] binary         // juga: var n integer in 0..5, var y >= 0
    r = A @ x - b       // singkatan, hanya untuk level ini
    min sumsq(r)            // atau max
    batas: 0 <= sum(x) <= 4 // label opsional; <=, >=, ==
end
```

- Dua level: bagian `upper` dan `lower`. Tiga level: `upper`, `middle`, `lower`.
- Fungsi: `sum mean sumsq mse dot norm1 abs relu T`, `x^2`, `@`, `x[i]`, `x[i, j]`. `exp log sin` dan lainnya: lihat bagian nonlinear di bawah.
- `solve(M)`, `solve(M, "engine")`, `solve(M, "auto", batas_detik)`, `solve(M, "auto", batas_detik, gap)`. Batas waktu bawaan 60 detik; `gap` relatif, mis. `1e-5` (bawaan `1e-4` untuk solver terpasang).
- `install_solver("highs", "ipopt")` memasang solver open-source sekali saja. Sesudah itu `"auto"` memakainya sendiri untuk model besar: HiGHS (atau solver MILP berperingkat lebih tinggi yang Anda punya) untuk LP/MILP, dan gabungan HiGHS + Ipopt untuk MINLP. Model kecil tetap dikerjakan mesin AXIRO.
- `"gabung"` memaksa gabungan MILP + NLP. Batas bawahnya sah untuk masalah asli; status `local_optimal` berarti solusinya layak tetapi `s.gap` belum mencapai yang diminta.
- Tri-level: tujuan = `min` upper + (kerugian terburuk atas middle dari `min` lower). Middle ditulis `max worst_case`.

### Skenario dan hasil berlabel

Struktur model ditulis sekali; tiap skenario hanya mengganti data luar yang dipakai model, lalu semuanya diselesaikan paralel.

```
r = scenarios(M, [["dasar"], ["beban_tinggi", "Pd", Pd * 1.03]], "auto", 300)
save_results(r, "hasil")      // satu CSV per variabel (skenario, label, nilai) + ringkasan.csv
```

Alurnya terinspirasi CVXlab (M. V. Rocco, SoftwareX 36, 103297, 2026); kodenya ditulis sendiri.

### Himpunan dan indeks

Bentuk matriks di atas tetap berlaku. Untuk model yang ditulis per indeks:

```
model Jadwal
    set G = {"g1", "g2", "g3"}              // label teks, atau 1..12, atau daftar dari program
    set T = 1..24
    set N = nama_simpul                     // daftar dari program
    set J in N * N = {("a", "b"), ("b", "c")}   // pasangan; anggotanya diperiksa terhadap N
    set Keluar[n in N] = {m for (n, m) in J}    // himpunan berindeks
    param D[T]                              // data program bernama D, diperiksa ukurannya
    param c[(i, j) in J] from tabel default 0   // tabel: label, label, nilai
    param cap[g in G] = 1.1 * Pmax[g]
    check[t in T] D[t] >= 0                 // pemeriksaan data
    var P[g in G, t in T] in 0..cap[g]
    var f[J, T] >= 0
    min sum[g in G, t in T] harga[g] * P[g, t]
    daya[t in T]: sum[g in G] P[g, t] == D[t]
    laju[g in G, t in T | t > first(T)]: P[g, t] - P[g, t - 1] <= 30
end
```

| Tulisan | Arti |
|---|---|
| `P[a, b, c, d, ...]` | Jumlah indeks tidak dibatasi; hanya kombinasi yang ada yang dibuat |
| `sum prod min max mean count [i in I \| syarat]` | Berlaku untuk satu suku sesudahnya; pakai kurung bila lebih |
| `\| syarat` | `== != < <= > >=`, `and or not`, `i in S`, `(i, j) in J` |
| `(n, m) in J` ketika `n` sudah berjalan | Hanya pasangan dengan `n` itu (dicari lewat tabel, bukan disisir) |
| `A + B`, `A - B`, `A & B`, `A * B` | Gabungan, selisih, irisan, hasil kali himpunan |
| `x[t - 1] else nilai` | Nilai pengganti bila indeks di luar himpunan. Tanpa `else`: galat, tidak diam-diam dianggap nol |
| `prev(T, t)`, `next(T, t)`, `wrap(T, t, k)`, `first`, `last`, `ord`, `card` | Urutan himpunan; `wrap` berputar |
| `if(syarat, a, b)` | Pilihan menurut data |
| `total[t in T] = sum[...] ...` | Ekspresi bernama berindeks |
| `u[g] == 1 -> kendala` | Berlaku hanya bila biner bernilai 1 (atau 0). Batasnya dihitung dari batas variabel |
| `kendala or kendala` | Minimal satu terpenuhi |
| `kendala soft denda` | Boleh dilanggar dengan denda per satuan; yang dilanggar ada di `s.soft` |
| `var x[I] semi in 10..50` | Bernilai 0, atau di antara 10 dan 50 |
| `pwl(x, X, Y)` | Fungsi sepotong-sepotong lewat titik (X, Y) |
| biner * ekspresi, `abs`, `min`, `max` | Dilinearkan otomatis secara tepat |

**Posisi dan label.** Di dalam model, indeks adalah label. Data program tanpa `param` boleh langsung dipakai, `b[g]`, bila ukurannya sama dengan himpunannya: label pertama mengambil elemen pertama (`b[0]` di program). Bila ukurannya berbeda, AXIRO berhenti dan meminta `param`, tidak menebak. Hasil `s.P[0, 2]` memakai posisi mulai 0; hasil menurut label diambil dengan `look(s, "P", "g1", 3)`.

| Fungsi | Hasil |
|---|---|
| `table(s, "P")` | Baris [label..., nilai] yang tidak nol (`"all"` untuk semua) |
| `look(s, "P", "g1", 3)`, `members(M, "G")` | Satu nilai menurut label; isi himpunan |
| `duals(M, s)` | Harga bayangan tiap kendala dan `rc_x` tiap variabel; variabel bulat dikunci pada solusinya |
| `slacks(M, s)` | Sisa ruang tiap kendala |
| `repair(M)` | Pelonggaran terkecil yang membuat model layak |
| `pool(M, k)` | `k` solusi terbaik dengan pilihan biner berbeda |
| `explain(M)`, `explain(M, "daya")` | Persamaan yang benar-benar dikirim ke solver |

Model tak layak menyebut anggotanya di `s.conflict`, misalnya `daya[3]`. Pesan galat menyebut baris, nama kendala, dan labelnya.

### Fungsi nonlinear, matriks, satuan, titik awal, dan callback

| Tulisan | Arti |
|---|---|
| `exp log sqrt sin cos tan tanh atan sinh cosh sigmoid asin acos`, `x^1.5`, `x^y`, `a / x` | Nonlinear dari variabel. Bila semua variabel di dalamnya berbatas, hasil `optimal` berarti optimum global dalam toleransi; `s.bound` memuat batasnya. Tanpa batas, hasilnya `local_optimal` |
| `var P[3, 3] symmetric`, `P >> 0`, `A'@P + P@A << 0`, `[P, B; B', R] >> 0` | Pertidaksamaan matriks linear (LMI/SDP). Tanpa `min`/`max`, margin terbesar dicari dan ada di `s.margin` |
| `trace(P)`, `eye(n)`, `zeros(n, m)`, `diag(v)`, `A'` | Bantuan matriks |
| `var P[T] unit "MW"`, `param dt = 1 unit "h"` | Satuan diperiksa di setiap penjumlahan dan kendala. `MW + MWh` ditolak; `MW + kW` ditolak dan pesannya memberi pengali, mis. `param k = 0.001 unit "MW/kW"` |
| `start x[1] = 3` | Titik awal per variabel |
| `solve(M, "auto", 60, s)` | Mulai dari hasil `s` sebelumnya |
| `solve_with(M, fungsi)` | `fungsi(s)` dipanggil pada tiap calon solusi: kembalikan teks kendala untuk menambahkannya, `0` untuk menerima, atau `"stop"` |

Pencarian global nonlinear dicoba dengan masalah Hock-Schittkowski 71 (17.0140173, terbukti) dan 60 masalah acak. Waktunya dapat tumbuh eksponensial menurut jumlah variabel nonlinear.

### Hasil `solve`

| Medan | Arti |
|---|---|
| `s.x`, `s.w`, ... | Nilai tiap variabel |
| `status` | Lihat tabel di bawah |
| `obj`, `bound`, `gap` | Nilai tujuan, batas terbukti, dan selisihnya |
| `viol` | Pelanggaran kendala, dihitung ulang dari teks model |
| `lower_obj`, `lower_gap` | Bi-level: nilai level bawah dan jaraknya dari optimum level bawah |
| `worst_case`, `iters`, `history` | Tri-level |

| `status` | Arti |
|---|---|
| `optimal` | Terbukti optimum global dalam toleransi |
| `local_optimal` | Optimum lokal (multi-start), **bukan** bukti global |
| `feasible` | Layak, tetapi bukti optimalitas belum selesai |
| `inaccurate` | Lolos solver tetapi gagal verifikasi ulang; jangan dipakai |
| `infeasible`, `unbounded`, `failed` | Tidak ada solusi untuk dipakai |

## Kendali

Sistem ditulis dengan `ss(A, B, C [, D [, Ts]])`, `tf(pembilang, penyebut [, Ts])`, atau blok `system`. SISO, SIMO, MISO, dan MIMO memakai fungsi yang sama; `Ts > 0` berarti waktu diskret.

```
system Bandul
    state th, w
    input u
    param b = 0.2, m = 1, l = 0.5
    th' = w                              // q'' untuk turunan kedua; x+ dan `sample 0.1` untuk diskret
    w' = 9.81/l*sin(th) - b/(m*l^2)*w + u/(m*l^2)
    y = th                               // tanpa state: sistem statik
end
k = lqr(linearize(Bandul, [0, 0], [0]), [10, 1], 1)
r = simulate(Bandul, k.K, [0.5, 0], 5)
```

| Bidang | Fungsi |
|---|---|
| Analisis linear | `poles tzeros is_stable dcgain ctrb obsv is_controllable is_observable gram hsv minreal balred c2d step_response impulse_response lsim freqresp sigma margins series parallel feedback` |
| Norma | `norm(G, 2)` (H2), `norm(G, inf)` (H-tak hingga) |
| Optimal | `lqr dlqr lqi lqr_finite lqg kalman care dare ocp` |
| Prediktif | `mpc` (linear, batas u, du, x, y), `nmpc` (nonlinear), `mpc_step` |
| Robust | `hinfsyn mixsyn mu_bound robust_feedback` (politop lewat LMI), atau tulis LMI sendiri di blok `model` |
| Lyapunov | `lyap dlyap lyapunov_check attraction` |
| Nonlinear | `linearize equilibrium relative_degree lie feedback_linearize smc backstepping mrac schedule` |
| Identifikasi | `arx armax subspace greybox rls ekf ukf` |
| Cerdas | blok `fuzzy`, `fuzzy_eval anfis neural predict narx lqr_learn` |
| PID | `pid tune_pid` |
| Simulasi dan notasi | `simulate(S, pengendali, x0, waktu [, pilihan])`, `latex(S)` |

`math_help("mpc")` mencetak cara pakai tiap fungsi. Contoh: folder `06_kendali`.

Yang perlu diingat: `ocp` dan `nmpc` mencari optimum lokal. `lyapunov_check` dan `attraction` memeriksa dengan kisi titik, jadi hasilnya bukti numerik, bukan bukti formal. `mu_bound` adalah batas atas.

### Diagram blok di ranah Laplace

```
diagram Posisi
    input r, d
    param Kp = 8, Kd = 2, T = 0.4
    e = r - y                    // penjumlah
    u = Kp*e - Kd*w
    w = 1/(T*s + 1)*(u - d)      // blok: fungsi alih dalam s dikali sinyal
    y = 1/s*w
    output y
end
figure "Kendali posisi"
    blocks Posisi                // atau: blocks Posisi, "symbol"
end
```

Satu baris satu sinyal, urutannya bebas. Baris tanpa sinyal, `G = 1/(s + 1)`, menjadi fungsi alih bernama. `tf(...)` dari program boleh langsung dipakai. Waktu tunda ditulis `exp(-0.8*s)` dan dihitung dengan pendekatan Pade orde 4 (`pade 6` untuk mengubahnya).

| Fungsi | Hasil |
|---|---|
| `blocks D` di dalam `figure` | Gambar diagram, disusun otomatis; bisa disimpan ke SVG, PDF, PNG |
| `transfer(D, "y", "r")` | Fungsi alih antara dua sinyal mana pun |
| `transfer_formula(D, "y", "r")`, `latex(D)` | Bentuk simbolik dengan aturan Mason, mis. `(K*Ti*s + K)/(...)` |
| `open_loop(D, "e")` | Loop dipotong di sinyal `e`; hasilnya untuk `margins`, `freqresp`, `root_locus` |
| `tf_text(G)`, `root_locus(L, K_maks)` | Fungsi alih sebagai teks; tempat kedudukan akar |

Diagram juga langsung diterima `poles`, `step_response`, `simulate`, `norm`, `lqr`, `c2d`, dan fungsi kendali lain. Batasnya: linear dan kontinu saja, dan tiap blok harus dapat direalisasikan (derajat pembilang tidak melebihi penyebut). Perkalian dua sinyal ditolak; untuk itu pakai blok `system`. Bentuk simbolik belum mendukung waktu tunda.

## Sistem tenaga listrik

Besaran dalam per unit pada basis `base MVA, Hz`; sudut dalam derajat; waktu dalam detik.

```
grid Kecil
    base 100, 60
    bus 1, "slack", v=1.04
    bus 2, "pv", p=1.63, v=1.025, qmin=-1, qmax=1
    bus 3
    load 3, p=1.8, q=0.6, z=0.5          // z, i: bagian impedansi dan arus konstan saat simulasi
    line 1, 3, r=0.01, x=0.085, b=0.176
    line 2, 3, r=0.01, x=0.1, b=0.1
    machine 1, h=23.6, xdp=0.06          // model klasik
    machine 2, h=6.4, xd=0.9, xdp=0.12, xq=0.86, xqp=0.2, td0=6, tq0=0.54
    exciter 2, model="static", ka=100, min=-5, max=6
    stabilizer 2, k=10
    governor 2, r=0.05, max=2.5
    fault 3, at=1, clear=1.05
end
r = simulate_grid(Kecil, 5)
```

| Perintah | Pilihan |
|---|---|
| `bus n, "slack"\|"pv"\|"pq"` | `v angle p q qmin qmax g b` |
| `load`, `shunt`, `line`, `transformer` | `p q z i zq iq`; `g b`; `r x b tap shift rate` |
| `machine n` | `h d ra sn name share`; klasik: `xdp`; dua sumbu: `xd xdp xq xqp td0 tq0`; subtransien: ditambah `xdpp xqpp xl td0pp tq0pp`. Dengan `sn=` data memakai basis mesin |
| `exciter n, model="static"\|"dc"` | `ka ta tb tc tr min max`; `ka ta ke te kf tf a b min max` |
| `governor n, model="steam"\|"hydro"` | `r t1 tch trh fhp min max`; `r rt tr tg tw min max` |
| `stabilizer n`, `converter n` | `k tw t1 t2 t3 t4 max`; `p q tp tq kv imax` |
| Kejadian (`at=`) | `fault trip close loadstep unit_trip converter_trip converter_step pref_step vref_step` |

| Fungsi | Hasil |
|---|---|
| `power_flow(G)` | Newton-Raphson dengan batas daya reaktif: `.v .angle .pg .qg .flow .loss` |
| `simulate_grid(G, waktu [, dt])` | Simulasi gangguan: `.t .delta .omega .freq .pe .efd .v .stable` |
| `small_signal(G)` | Nilai eigen, frekuensi, redaman, dan keadaan yang berperan |
| `critical_time(G, bus [, [dari, ke]])` | Waktu pemutusan kritis |
| `voltage_curve(G)` | Kurva P-V sampai titik runtuh |
| `ybus(G)` | Matriks admitansi |

Modul ini ditulis dari persamaan buku teks (Sauer & Pai 1998; Kundur 1994), tanpa memakai kode simulator lain. Pemeriksaannya:

| Yang diperiksa | Acuan | AXIRO |
|---|---|---|
| 9 bus, mode elektromekanik | -0.721 ± j12.749 dan -0.191 ± j8.367 (Sauer & Pai) | -0.720 ± j12.746 dan -0.191 ± j8.366 |
| Dua area, sudut G1, G2, G4 | 20.2, 10.5, -17.0 derajat (Kundur) | 20.27, 10.51, -16.99 |
| Dua area, mode antar-area tanpa AVR | 0.545 Hz, redaman 0.032 (Kundur, dengan saturasi) | 0.545 Hz, redaman 0.036 (tanpa saturasi) |
| Satu mesin, waktu pemutusan kritis | 0.2642 s (kriteria luas sama) | 0.2642 s |
| 9 bus, tiga waktu pemutusan kritis | program terpisah dengan SciPy | sama dalam 0.5 ms |

**Belum ada:** saturasi magnet, motor induksi, gangguan tak seimbang, relai proteksi, estimasi keadaan, HVDC, dan konverter pembentuk jaringan. Batas saluran hanya dilaporkan, tidak memutus saluran. Contoh: folder `07_sistem_tenaga`.

## Mesin yang dipilih otomatis

| Bentuk masalah | Mesin | Jaminan |
|---|---|---|
| LP | `simplex` (dual simplex), `ipm`, atau `pdhg` untuk ukuran besar | Global |
| QP, SOCP cembung | `ipm` (interior-point) | Global |
| MILP | `bnc` (branch-and-cut) | Global |
| Integer, `relu`/`abs` tak cembung, `x*y` | Branch-and-bound tanpa Big-M + McCormick | Global |
| Bi-level, level bawah LP/QP | KKT + branch-and-bound komplementaritas | Global (optimistik) |
| Bi-level, data level bawah nonlinear terhadap level atas | Gradien implisit + BFGS multi-start | Lokal |
| Tri-level min-max-min | Column-and-constraint generation | Global |

`print(analyze(M))` menjelaskan jenis masalah, mesin yang dipilih, alasannya, dan peringatan seperti Big-M yang terlalu longgar. Model yang tidak layak menyebut kendala yang saling bertentangan di `s.conflict`.

### Solver luar

AXIRO tidak menyertakan solver luar; semuanya berjalan sebagai program terpisah.

- **Open-source**: tekan **Solvers** lalu **Install** (atau `axiro solver install highs`). Berlaku di Windows untuk HiGHS, SCIP, Ipopt, CBC, Clp, GLPK, lp_solve, OSQP, dan SCS. Unduhan berasal dari conda-forge, disimpan di `%LOCALAPPDATA%\Axiro\solvers`, dan dapat dihapus dengan **Remove**.
- **Komersial** (Gurobi, CPLEX, Xpress, COPT, MOSEK, Knitro, CONOPT, BARON): tombolnya membuka situs resmi. Pasang dengan lisensi Anda sendiri; AXIRO lalu menemukannya.
- Couenne, SHOT, Bonmin, SYMPHONY, cuOpt, cuPDLPx: unduh dari situsnya, lalu tunjukkan letaknya dengan **Locate...**.

```
print(solvers())            // daftar, lisensi, status, dan alamat unduh
s = solve(M, "gurobi")  // atau cplex, highs, scip, ...
s = solve(M, "best")    // peringkat tertinggi yang terpasang; bila tidak ada, mesin AXIRO
```

Program juga dicari di `PATH` dan `AXIRO_SOLVER_DIR`.

Sudah dicocokkan dengan hasil mesin AXIRO: HiGHS, SCIP, Couenne, CBC, Clp, SYMPHONY, GLPK, lp_solve, OSQP, SCS, Ipopt, Bonmin (Couenne lewat antarmuka Python). Solver lain, termasuk semua yang komersial, **belum diuji dengan program aslinya**; tekan **Test** setelah memasangnya.

## Check & Repair

- Setelah galat, tekan **Repair**, atau `F8` untuk memeriksa tanpa menjalankan. Perbaikan ditampilkan sebagai diff dan baru dipakai setelah Anda menekan **Apply Fix**; `Ctrl+Z` mengembalikannya.
- Aturan bawaan bekerja tanpa internet. Model bahasa bersifat opsional: Ollama di komputer sendiri, atau layanan yang kompatibel dengan OpenAI. Dengan layanan luar, isi skrip dikirim ke penyedia itu. Kunci API tidak disimpan ke disk.

## Batasan

- Level bawah harus kontinu dan cembung; tri-level mensyaratkan level bawah linear.
- Engine implisit hanya menerima batas `var` di level atas, bukan kendala.
- Bukti optimum global untuk `x*y` dan fungsi nonlinear membutuhkan batas pada variabelnya.
- Pencarian global tumbuh eksponensial pada kasus terburuk. Cocok untuk puluhan integer/neuron, bukan jaringan besar; pelatihan jaringan besar tetap memakai AutoDiff.
- Seluruh mesin optimasi berjalan di CPU.

## Uji

```powershell
cd axiro-lang
cargo test --release
cd ..\crates\axiro-solver
cargo test --release
```

Solver dicocokkan dengan enumerasi, pencarian grid, dan solver lain pada masalah acak.

Skrip untuk mengulang semua hasil makalah (*scripts that reproduce the results of the paper*): [`paper_reproducibility/REPRODUCE.md`](paper_reproducibility/REPRODUCE.md).

## Lisensi

Seluruh kode AXIRO (`axiro-lang/`, `axiro-studio/`, dan `crates/` termasuk mesin optimasi `axiro-solver` dan modul AML) berlisensi **MIT License** (lihat `LICENSE`). Tidak ada ketergantungan pada mesin eksternal berlisensi komersial atau copyleft.

- `deny.toml` menolak pustaka berlisensi GPL, LGPL, dan sejenisnya. Jalankan `cargo deny --manifest-path axiro-studio/src-tauri/Cargo.toml check` setiap kali menambah pustaka.
- `THIRD_PARTY_LICENSES.txt` harus ikut saat AXIRO dibagikan; installer sudah menyertakannya. Perbarui dengan `python tools/third_party.py`.

## Asal gagasan dan merek

Kompiler, mesin virtual, solver, dan mesin gambar AXIRO ditulis sendiri dalam bahasa Rust; pustaka pihak ketiga dan lisensinya ada di `THIRD_PARTY_LICENSES.txt`. Versi pertama presolve dan percabangan komplementaritas bi-level diadaptasi dari [BEERS](https://beers-solver.com) (Kleinert, Lefebvre, dan Schmidt; Lisensi MIT) dan kemudian ditulis ulang (`crates/axiro-solver/src/complement.rs`). Gaya sintaksnya terinspirasi beberapa bahasa yang lazim di bidang ilmiah, antara lain MATLAB, Python, Julia, dan Rust. AXIRO tidak berafiliasi dengan, dan tidak didukung oleh, pemilik bahasa atau solver mana pun. Semua nama produk adalah merek pemiliknya masing-masing dan disebut hanya sebagai keterangan.

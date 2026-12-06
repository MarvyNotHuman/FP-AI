const el = (id) => document.getElementById(id);

const bahanInput = el("bahan-input");
const preferensiInput = el("preferensi-input"); 
const btnRacik = el("btn-racik");
const btnText = el("btn-text");
const pesanError = el("pesan-error");
const hasilResep = el("hasil-resep");
const riwayatList = el("riwayat-list");
const btnRefresh = el("btn-refresh");
const porsiInput = el("porsi-input");
let resepAktif = null;

function tampilkanError(pesan) {
  pesanError.textContent = pesan;
  pesanError.hidden = false;
}

function sembunyikanError() {
  pesanError.hidden = true;
  pesanError.textContent = "";
}

function formatWaktu(iso) {
  try {
    const d = new Date(iso.replace(" ", "T") + "Z");
    return d.toLocaleString("id-ID", {
      day: "2-digit", month: "short", year: "numeric",
      hour: "2-digit", minute: "2-digit"
    });
  } catch (e) {
    return iso;
  }
}

function renderResep(resep) {
  resepAktif = resep;
  // Sembunyikan pesan pembuka jika ada
  const welcomeState = el("welcome-state");
  if (welcomeState) welcomeState.hidden = true;

  el("hasil-nama").textContent = resep.nama_menu;
  el("hasil-deskripsi").textContent = resep.deskripsi || "";

  // Tampilkan hasil prediksi ANN di badge
  const elKategori = el("hasil-kategori");
  if (elKategori && resep.kategori_ann) {
    elKategori.textContent = resep.kategori_ann;
  }
  el("hasil-confidence").textContent =
    resep.confidence_ann !== undefined
      ? `Keyakinan ANN: ${resep.confidence_ann.toFixed(1)}%`
      : "";
  el("hasil-skor-rekomendasi").textContent =
    resep.skor_kemiripan_resep !== undefined
      ? `Kemiripan resep: ${resep.skor_kemiripan_resep.toFixed(1)}%`
      : "";
  el("hasil-biaya").textContent =
    resep.estimasi_biaya ? `Estimasi biaya: Rp${Number(resep.estimasi_biaya).toLocaleString("id-ID")}` : "";
  const nutrisi = resep.estimasi_nutrisi;
  el("hasil-nutrisi").textContent = nutrisi
    ? `Perkiraan ${nutrisi.kalori_kcal} kkal · gula ${nutrisi.gula_perkiraan_g} g`
    : "";

  const ulBahan = el("hasil-bahan");
  ulBahan.innerHTML = "";
  (resep.bahan || []).forEach((b) => {
    const li = document.createElement("li");
    li.textContent = `${b.item} — ${b.takaran}`;
    ulBahan.appendChild(li);
  });

  const olLangkah = el("hasil-langkah");
  olLangkah.innerHTML = "";
  (resep.langkah || []).forEach((l) => {
    const li = document.createElement("li");
    li.textContent = l;
    olLangkah.appendChild(li);
  });

  const tipsWrap = el("hasil-tips-wrap");
  if (resep.tips) {
    el("hasil-tips").textContent = resep.tips;
    tipsWrap.hidden = false;
  } else {
    tipsWrap.hidden = true;
  }

  const referensiWrap = el("hasil-referensi-wrap");
  if (resep.referensi_dataset) {
    el("hasil-referensi").textContent =
      `Racikan ini terinspirasi dari pola resep: ${resep.referensi_dataset} (dataset Coffee Shop Chain Recipes, Kaggle).`;
    referensiWrap.hidden = false;
  } else {
    referensiWrap.hidden = true;
  }

  hasilResep.hidden = false;
  hasilResep.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderRiwayat(daftar) {
  riwayatList.replaceChildren();

  if (!daftar || daftar.length === 0) {
    const kosong = document.createElement("p");
    kosong.className = "riwayat-kosong";
    kosong.textContent = "belum ada eksperimen. racik menu pertamamu di atas!";
    riwayatList.appendChild(kosong);
    return;
  }

  daftar.forEach((r) => {
    const item = document.createElement("div");
    item.className = "riwayat-item";
    const nama = document.createElement("p");
    nama.className = "riwayat-nama";
    nama.textContent = r.nama_menu;
    const dari = document.createElement("p");
    dari.className = "riwayat-meta";
    dari.textContent = `dari: ${r.bahan_input}`;
    const waktu = document.createElement("p");
    waktu.className = "riwayat-meta";
    waktu.textContent = formatWaktu(r.created_at);
    const favorit = document.createElement("button");
    favorit.type = "button";
    favorit.textContent = r.favorit ? "Favorit" : "Simpan favorit";
    favorit.addEventListener("click", async (event) => {
      event.stopPropagation();
      await ubahFavorit(r.id, !r.favorit);
    });
    const hapus = document.createElement("button");
    hapus.type = "button";
    hapus.textContent = "Hapus";
    hapus.addEventListener("click", async (event) => {
      event.stopPropagation();
      await hapusRiwayat(r.id);
    });
    item.append(nama, dari, waktu, favorit, hapus);
    item.addEventListener("click", () => renderResep(r));
    riwayatList.appendChild(item);
  });
}

async function hapusRiwayat(id) {
  if (!window.confirm("Hapus resep dari riwayat?")) return;
  const res = await fetch(`/api/riwayat/${id}`, { method: "DELETE" });
  if (res.ok) muatRiwayat();
}

async function ubahFavorit(id, favorit) {
  const res = await fetch(`/api/riwayat/${id}/favorit`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ favorit }),
  });
  if (res.ok) muatRiwayat();
}

async function muatRiwayat() {
  try {
    const res = await fetch("/api/riwayat");
    if (!res.ok) throw new Error("gagal memuat riwayat");
    const data = await res.json();
    renderRiwayat(data);
  } catch (e) {
    riwayatList.replaceChildren();
    const gagal = document.createElement("p");
    gagal.className = "riwayat-kosong";
    gagal.textContent = "gagal memuat riwayat. cek koneksi ke server.";
    riwayatList.appendChild(gagal);
  }
}

async function racikMenu() {
  const bahan = bahanInput.value.trim();
  // Ambil nilai dari kolom preferensi
  const preferensi = preferensiInput ? preferensiInput.value.trim() : ""; 
  const porsi = porsiInput ? Number(porsiInput.value) : 1;

  sembunyikanError();

  if (!bahan) {
    tampilkanError("tulis dulu bahan yang kamu punya, ya!");
    return;
  }

  btnRacik.disabled = true;
  btnText.textContent = "lagi diracik...";

  try {
    const res = await fetch("/api/racik", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // Masukkan preferensi ke dalam data JSON yang dikirim
      body: JSON.stringify({ bahan: bahan, preferensi: preferensi, porsi: porsi }),
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "terjadi kesalahan di server");
    }

    renderResep(data);
    muatRiwayat();
  } catch (e) {
    tampilkanError(e.message);
  } finally {
    btnRacik.disabled = false;
    btnText.textContent = "Racik Menu!";
  }
}

btnRacik.addEventListener("click", racikMenu);
btnRefresh.addEventListener("click", muatRiwayat);
el("btn-cetak").addEventListener("click", () => window.print());
el("btn-favorit").addEventListener("click", async () => {
  if (!resepAktif || !resepAktif.id) {
    tampilkanError("Racikan belum tersimpan sebagai riwayat.");
    return;
  }
  await ubahFavorit(resepAktif.id, true);
});

bahanInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) racikMenu();
});

// Fitur tambahan: tekan Enter di kolom preferensi akan langsung meracik
if (preferensiInput) {
  preferensiInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") racikMenu(); 
  });
}

// muat riwayat begitu halaman dibuka
muatRiwayat();
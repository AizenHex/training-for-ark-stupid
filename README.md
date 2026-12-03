# Datavidia 11.0 Task 3 — v5 Server Training Bundle (100% FAQ #1–#19 Pure Neural Encoder-Only)

Pipeline siap-jalan untuk **RTX A6000 48 GB** (budget ~$4 ≈ 4,2 jam) / **A100** / **H100** / **L40S** / **4090**:
- **Model 1 (`server_v5_eda18_conformer_slot.ipynb`):** 12-layer Conformer (`d=512, L=12, H=8, ff=1536, ~47M params`, `bs=32`), **12-Mode Exact Marginal Mixture** (Ruling #1 BOLEH) + **HANYA fitur EDA resmi FAQ #18** (hitungan vokal/konsonan/kata `mod p` + shift support sejajar; **0** transformasi kandidat `reverse/redup/rot/vrot/palindrom`). Time-guard default: `105 menit` + `N_TTA=16`.
- **Model 2 (`server_v5_raw_conformer_ctc.ipynb`):** 12-layer **100% Pure Raw-Token Conformer-CTC** (`~47M params`, `bs=32`, 24-frame alignment-free CTC + Exact Prefix Beam Search, Ruling #2 BOLEH). Time-guard default: `100 menit` + `N_TTA=16`.
- **Ensemble (`server_v5_pure_neural_ensemble.ipynb`):** **0% Retrieval / 0% Neighbor-IDF** (patuh penuh FAQ #19!), otomatis menggabungkan seluruh prediksi server + prediksi lokal v4 yang ditaruh di `./outputs/`.
- **Full Traces & SHA-256 Audit:** Setiap notebook dieksekusi langsung dengan `execution_count` & output trace tersimpan ke `./outputs/*.ipynb`, lengkap dengan audit `SHA256 before==after` dan `.grad == 0`.

---

## Cara Jalankan di SSH Server DataCrunch (RTX A6000 48 GB)

### 1. Clone repo di SSH server
```bash
git clone https://github.com/AizenHex/training-for-ark-stupid.git
cd training-for-ark-stupid
mkdir -p data outputs
```

### 2. Upload dataset (`16,2 MB`, ~2 detik) dari PowerShell laptop
```powershell
scp "Q:\DATAVIDIA TASK 3\task-3-datavidia-11-0.zip" root@<SERVER_IP>:~/training-for-ark-stupid/data/

# (Opsional — direkomendasikan agar ensemble otomatis menggabungkan 3 model v4 lokal + 2 model besar server!)
scp "Q:\DATAVIDIA TASK 3\Other Version\date-av-the-a-3\raw_preds\v4_raw_*_tta8_*_raw.pkl" root@<SERVER_IP>:~/training-for-ark-stupid/outputs/
```

### 3. Jalankan (Pilih salah satu: Docker atau Bare-Metal)

**Cara A — Docker (direkomendasikan, 1 perintah):**
```bash
sed -i 's/\r$//' start_docker_a6000.sh
bash start_docker_a6000.sh all
docker logs -f dv3-v5
```

**Cara B — Bare-Metal (jika VM DataCrunch sudah terpasang PyTorch + CUDA):**
```bash
sed -i 's/\r$//' run_baremetal.sh
tmux new -s train "bash run_baremetal.sh all"
```

### 4. Download hasil dari `./outputs/` sebelum matikan server
```powershell
mkdir -Force "Q:\DATAVIDIA TASK 3\server_outputs"
scp root@<SERVER_IP>:~/training-for-ark-stupid/outputs/submission_v5_pure_neural_final.csv "Q:\DATAVIDIA TASK 3\"
scp root@<SERVER_IP>:~/training-for-ark-stupid/outputs/*.pkl "Q:\DATAVIDIA TASK 3\server_outputs\"
scp root@<SERVER_IP>:~/training-for-ark-stupid/outputs/*.ipynb "Q:\DATAVIDIA TASK 3\server_outputs\"
scp root@<SERVER_IP>:~/training-for-ark-stupid/outputs/*_best.pt "Q:\DATAVIDIA TASK 3\server_outputs\"
```

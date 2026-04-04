# Building on Raspberry Pi 4 (Ubuntu 24.04)

Bonsai-8B (8B parameters, 1-bit) runs on a Raspberry Pi 4 with 4 GB RAM using CPU-only inference. No code patches are needed — the PrismML fork compiles directly with GCC 13.

## Results

| Model | Context | RAM used | RAM free | Prompt | Generation |
|-------|---------|----------|----------|--------|------------|
| Bonsai-8B | 4096 | 1.4 GB | 2.3 GB | 0.8 t/s | 0.6 t/s |
| Bonsai-8B | 512 | 1.2 GB | 2.6 GB | 0.9 t/s | 0.7 t/s |
| Bonsai-1.7B | 512 | 591 MB | 3.0 GB | 3.1 t/s | 2.0 t/s |

With Q8_0 KV cache quantization (`-ctk q8_0 -ctv q8_0`), RAM usage drops by ~230 MB with minimal quality impact.

## Prerequisites

| Component | Version | Notes |
|-----------|---------|-------|
| Board | Raspberry Pi 4 Model B | 4 GB RAM model |
| OS | Ubuntu 24.04 (arm64) | Raspberry Pi OS also works |
| GCC | 13+ | `sudo apt install gcc g++` |
| CMake | 3.18+ | Included in Ubuntu 24.04 |
| Swap | 4-9 GB recommended | See below |

## 1. Set Up Swap

The model fits in RAM, but having extra swap prevents OOM during compilation and provides a safety net.

```bash
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Protect kernel memory:

```bash
sudo sysctl -w vm.min_free_kbytes=131072
echo 'vm.min_free_kbytes=131072' | sudo tee -a /etc/sysctl.conf
```

## 2. Install Dependencies

```bash
sudo apt update
sudo apt install -y gcc g++ cmake git wget curl
```

## 3. Clone and Build

```bash
git clone https://github.com/PrismML-Eng/llama.cpp.git pi-llamita
cd pi-llamita
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j4
```

Build takes ~5-10 minutes on RPi 4.

> **Note:** No patches needed. GCC 13 supports C++17, ARM NEON works natively, and there's no CUDA to worry about.

## 4. Download a Model

```bash
# Bonsai-8B (recommended — best quality, fits in 4 GB RAM)
wget -O bonsai-8b.gguf \
  https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B.gguf

# Bonsai-1.7B (faster, lower quality)
wget -O bonsai-1.7b.gguf \
  https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B.gguf
```

## 5. Run

### CLI

```bash
./build/bin/llama-cli \
  -m bonsai-8b.gguf \
  -c 4096 -t 4 \
  -ctk q8_0 -ctv q8_0 \
  -p "What is Linux?"
```

### Web UI (server)

```bash
./build/bin/llama-server \
  -m bonsai-8b.gguf \
  -c 4096 -t 4 \
  -ctk q8_0 -ctv q8_0 \
  --host 0.0.0.0 --port 8080
```

Then open `http://<pi-ip>:8080` in your browser.

## 6. Run as a Service (optional)

```bash
sudo tee /etc/systemd/system/llama-server.service << 'EOF'
[Unit]
Description=pi-llamita Bonsai-8B Server
After=network.target

[Service]
Type=simple
User=$USER
ExecStart=/home/$USER/pi-llamita/build/bin/llama-server \
  -m /home/$USER/bonsai-8b.gguf \
  -c 4096 --host 0.0.0.0 --port 8080 \
  -a bonsai-8b -t 4 -ctk q8_0 -ctv q8_0
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable llama-server
sudo systemctl start llama-server
```

## Recommended Flags

| Flag | Value | Why |
|------|-------|-----|
| `-c 4096` | Context size | Good balance of memory and conversation length |
| `-t 4` | Threads | Use all 4 cores |
| `-ctk q8_0 -ctv q8_0` | KV cache quantization | Saves ~230 MB RAM with minimal quality loss |

## Memory Comparison: RPi 4 vs Jetson Nano

Both running Bonsai-8B with context 4096:

| | Raspberry Pi 4 (CPU) | Jetson Nano (CUDA) |
|--|---------------------|-------------------|
| RAM total | 3784 MB | 3963 MB |
| RAM used | 1433 MB | ~2500 MB |
| RAM free | 2355 MB | ~980 MB |
| KV cache | 306 MB (Q8_0) | 576 MB (FP16) |
| Compute buffer | 156 MB | 328 MB |
| Prompt | 0.8 t/s | 2.1 t/s |
| Generation | 0.6 t/s | 1.1 t/s |

The RPi uses ~1 GB less RAM because it doesn't have CUDA driver overhead or duplicated CPU/GPU buffers. The Jetson is ~2x faster thanks to GPU acceleration.

> **Note:** KV cache Q8_0 works on RPi (CPU) but crashes on Jetson (CUDA) — see [issue #2](https://github.com/coverblew/llamita.cpp/issues/2).

## Troubleshooting

- **OOM during build**: Reduce to `-j2` or `-j1`, ensure swap is configured
- **Slow first response**: Model loading takes 30-60 seconds, subsequent responses are faster
- **Context exceeded error**: Start a new conversation or reduce `-c`
- **0.6 tok/s is too slow**: Use Bonsai-1.7B (2.0 tok/s) for faster but lower quality responses

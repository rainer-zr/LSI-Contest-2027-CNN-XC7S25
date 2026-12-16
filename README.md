# LSI-Contest-2027-CNN-XC7S25

> **30th LSI Design Contest in Hokkaido** — Class 1 / Level 2 (Intermediate)  
> Hardware CNN Accelerator for 4-Class Image Classification on AMD Spartan-7 XC7S25

## 🎯 Task
Implement a Convolutional Neural Network (CNN) on the **AMD Spartan-7 XC7S25CSGA225-1** FPGA (mounted on the ZERO7 Raspberry Pi HAT) to classify **32×32 RGB images** into **4 classes**: Cat, Dog, Deer, Horse (CIFAR-4 subset).

## 🏗️ Architecture
- **Model**: Lightweight 2-layer 2D-CNN (Conv → Pool → Conv → GAP → Dense)
- **Quantization**: INT8 weights & activations, INT40 accumulators
- **Target Device**: AMD XC7S25CSGA225-1 (Spartan-7)
- **Host**: Raspberry Pi 5 via ZERO7 GPIO HAT
- **Key Feature**: **100% bit-exact equivalence** between Python golden model and Verilog RTL

## 📊 Design Goals
| Metric | Target |
|---|---|
| Accuracy | ≥ 85% on validation set |
| Latency | < 10 ms / image (> 100 FPS) |
| Resource Utilization | < 80% LUT/FF/BRAM/DSP |
| Timing Closure | WNS ≥ 0 @ 100 MHz |

## 👥 Team
- Rainer Zaviere Raffi — 101022300061
- Annisa Ririen Nasyifa Lenggogeny — 101022330123
- Thomas Aquinas Nathaniel — 101022330145

## 📜 License
MIT License — see [LICENSE](LICENSE) for details.

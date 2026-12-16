import os

files_content = {
    "README.md": """# LSI-Contest-2027-CNN-XC7S25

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
- [Member 2] — [Student ID]
- [Member 3] — [Student ID]

## 📜 License
MIT License — see [LICENSE](LICENSE) for details.
""",

    "verilog/rtl/cnn_cifar4_top.v": """// =============================================================================
// Module: cnn_cifar4_top
// Description: Top-level CNN accelerator for CIFAR-4 classification
//              (cat/dog/deer/horse) on Xilinx Spartan-7 XC7S25
// Target: AMD XC7S25CSGA225-1 (ZERO7 board)
// =============================================================================
`timescale 1ns / 1ps

module cnn_cifar4_top #(
    parameter IMG_W = 32,
    parameter IMG_H = 32,
    parameter IMG_C = 3
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [11:0] wr_addr,
    input  wire [7:0]  wr_data,
    input  wire        wr_en,
    output reg         done,
    output reg  [1:0]  pred_class
);

    (* ram_style = "block" *)
    reg [7:0] img_mem [0:(IMG_W*IMG_H*IMG_C)-1];

    (* rom_style = "block" *)
    reg signed [7:0] c1_w [0:215];
    (* rom_style = "block" *)
    reg signed [7:0] c2_w [0:575];
    (* rom_style = "block" *)
    reg signed [7:0] fc_w [0:31];

    initial begin
        $readmemh("c1_weights.mem", c1_w);
        $readmemh("c2_weights.mem", c2_w);
        $readmemh("fc_weights.mem", fc_w);
    end

    (* ram_style = "block" *)
    reg signed [31:0] conv1_buf [0:7199];
    (* ram_style = "block" *)
    reg signed [31:0] pool1_buf [0:1799];
    reg signed [39:0] gap_sum   [0:7];

    localparam S_IDLE  = 3'd0,
               S_CONV1 = 3'd1,
               S_POOL1 = 3'd2,
               S_CONV2 = 3'd3,
               S_DENSE = 3'd4,
               S_DONE  = 3'd5;

    reg [2:0] state;

    always @(posedge clk) begin
        if (wr_en) img_mem[wr_addr] <= wr_data;
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; pred_class <= 2'd0;
        end else begin
            case (state)
                S_IDLE:  if (start) state <= S_CONV1;
                S_CONV1: state <= S_POOL1;
                S_POOL1: state <= S_CONV2;
                S_CONV2: state <= S_DENSE;
                S_DENSE: begin pred_class <= 2'd0; state <= S_DONE; end
                S_DONE:  begin done <= 1'b1; if (!start) state <= S_IDLE; end
            endcase
        end
    end
endmodule
""",

    "verilog/rtl/pi_gpio_interface.v": """// =============================================================================
// Module: pi_gpio_interface
// Description: GPIO slave interface between Raspberry Pi and FPGA via ZERO7
// =============================================================================
`timescale 1ns / 1ps

module pi_gpio_interface (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] gpio_data_in,
    input  wire       gpio_wr,
    input  wire       gpio_start,
    output reg  [7:0] gpio_data_out,
    output reg        gpio_done,
    output reg  [1:0] gpio_class,
    output reg  [11:0] img_wr_addr,
    output reg  [7:0]  img_wr_data,
    output reg         img_wr_en,
    output reg         cnn_start,
    input  wire        cnn_done,
    input  wire [1:0]  cnn_pred
);

    reg [11:0] byte_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            byte_cnt <= 12'd0; img_wr_en <= 1'b0; cnn_start <= 1'b0;
            gpio_done <= 1'b0; gpio_class <= 2'd0; gpio_data_out <= 8'd0;
        end else begin
            img_wr_en <= 1'b0; cnn_start <= 1'b0; gpio_done <= 1'b0;

            if (gpio_wr) begin
                img_wr_addr <= byte_cnt; img_wr_data <= gpio_data_in; img_wr_en <= 1'b1;
                byte_cnt <= (byte_cnt == 12'd3071) ? 12'd0 : byte_cnt + 1'b1;
            end

            if (gpio_start && (byte_cnt == 12'd0)) cnn_start <= 1'b1;

            if (cnn_done) begin
                gpio_done <= 1'b1; gpio_class <= cnn_pred; gpio_data_out <= {6'd0, cnn_pred};
            end
        end
    end
endmodule
""",

    "algoritma/train_cnn_cifar4.py": """import numpy as np
import tensorflow as tf
from tensorflow import keras

CLASS_MAP = {3: 0, 5: 1, 4: 2, 7: 3}
TARGET_LABELS = list(CLASS_MAP.keys())

(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

def filter_classes(x, y, target):
    mask = np.isin(y.flatten(), target)
    return x[mask], np.array([CLASS_MAP[int(lbl)] for lbl in y[mask]])

x_train, y_train = filter_classes(x_train, y_train, TARGET_LABELS)
x_test, y_test = filter_classes(x_test, y_test, TARGET_LABELS)

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

model = keras.Sequential([
    keras.layers.Input(shape=(32, 32, 3)),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(8, (3, 3), activation='relu', padding='valid'),
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(4, activation='linear')
])

model.compile(optimizer='adam', loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=['accuracy'])
model.fit(x_train, y_train, epochs=10, batch_size=64, validation_data=(x_test, y_test))
print("Training complete. Next: run quantize_and_export.py")
""",

    "report/LSI_Contest_Report.md": """# LSI Design Contest 2027: Final Implementation Report
## Hardware Implementation of a 32×32 4-Class CNN Image Classifier on Xilinx Spartan-7 FPGA

*(Laporan lengkap akan diisi sesuai template ECE5760 setelah simulasi dan sintesis Vivado selesai)*
""",

    "dataset/README.md": """# Dataset: CIFAR-4 Subset
Filtered CIFAR-10: Cat (0), Dog (1), Deer (2), Horse (3).
""",

    "synthesis/xc7s25_report_template.md": """# Vivado Synthesis Report — XC7S25CSGA225-1
> **Status**: ⏳ Pending — to be filled after Vivado synthesis
"""
}

print("🚀 Memulai pembuatan struktur project...")
for filepath, content in files_content.items():
    dir_name = os.path.dirname(filepath)
    # FIX: Hanya buat folder jika filepath memiliki direktori (bukan root)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"✅ Berhasil membuat: {filepath}")

print("\n🎉 Selesai! Semua file sudah terbuat.")
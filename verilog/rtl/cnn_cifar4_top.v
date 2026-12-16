// =============================================================================
// Module: cnn_cifar4_top
// Description: Full 2-layer CNN accelerator for CIFAR-4 classification
//              (cat/dog/deer/horse) on Xilinx Spartan-7 XC7S25
// Architecture: Conv1(3x3x8) -> Pool1(2x2) -> Conv2(3x3x8) -> GAP -> Dense(4)
// Quantization: INT8 weights/activations, INT32 accumulators, bit-shift scaling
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

    // ---------------------------------------------------------------------
    // 1. Memory: Input Image Buffer (32x32x3 = 3072 bytes)
    // ---------------------------------------------------------------------
    (* ram_style = "block" *)
    reg [7:0] img_mem [0:(IMG_W*IMG_H*IMG_C)-1];

    // 2. Weight ROMs (Loaded from .mem files)
    (* rom_style = "block" *) reg signed [7:0] c1_w [0:215]; // 3x3x3x8
    (* rom_style = "block" *) reg signed [7:0] c2_w [0:575]; // 3x3x8x8
    (* rom_style = "block" *) reg signed [7:0] fc_w [0:31];  // 8x4

    initial begin
        $readmemh("c1_weights.mem", c1_w);
        $readmemh("c2_weights.mem", c2_w);
        $readmemh("fc_weights.mem", fc_w);
    end

    // 3. Feature Map Buffers
    (* ram_style = "block" *) reg signed [31:0] conv1_buf [0:7199]; // 30x30x8
    (* ram_style = "block" *) reg signed [31:0] pool1_buf [0:1799]; // 15x15x8
    reg signed [31:0] gap_sum [0:7]; // Global Average Pooling accumulators

    // ---------------------------------------------------------------------
    // 4. FSM States
    // ---------------------------------------------------------------------
    localparam S_IDLE  = 3'd0,
               S_CONV1 = 3'd1,
               S_POOL1 = 3'd2,
               S_CONV2 = 3'd3,
               S_GAP   = 3'd4,
               S_DENSE = 3'd5,
               S_DONE  = 3'd6;

    reg [2:0] state;
    reg [3:0] f;      // Filter index
    reg [4:0] r, c;   // Row, Col
    reg signed [31:0] acc; // MAC Accumulator

    // ---------------------------------------------------------------------
    // 5. Pixel Write Logic (From Raspberry Pi)
    // ---------------------------------------------------------------------
    always @(posedge clk) begin
        if (wr_en) img_mem[wr_addr] <= wr_data;
    end

    // ---------------------------------------------------------------------
    // 6. Main CNN Datapath & FSM
    // ---------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; pred_class <= 2'd0;
        end else begin
            done <= 1'b0; // Default de-assert done

            case (state)
                // --- IDLE: Wait for start signal ---
                S_IDLE: begin
                    if (start) begin
                        f <= 4'd0; r <= 5'd0; c <= 5'd0;
                        state <= S_CONV1;
                    end
                end

                // --- CONV1: 3x3 Conv, 8 filters, 3 channels -> 30x30x8 ---
                S_CONV1: begin
                    // Initialize accumulator with bias (simplified: bias = 0 for now, add later)
                    acc = 32'sd0; 
                    
                    // 3x3x3 MAC loop (unrolled by synthesizer)
                    for (integer ch = 0; ch < 3; ch++) begin
                        for (integer kr = 0; kr < 3; kr++) begin
                            for (integer kc = 0; kc < 3; kc++) begin
                                integer img_idx = ((r+kr)*IMG_W + (c+kc))*IMG_C + ch;
                                integer w_idx = f*27 + ch*9 + kr*3 + kc;
                                acc = acc + ($signed({24'b0, img_mem[img_idx]}) * $signed({24'b0, c1_w[w_idx]}));
                            end
                        end
                    end
                    
                    // ReLU & Quantization (shift right 8 bits)
                    conv1_buf[f*900 + r*30 + c] <= (acc > 0) ? (acc >>> 8) : 32'sd0;

                    // Pixel iteration logic
                    if (c == 5'd29) begin
                        c <= 5'd0;
                        if (r == 5'd29) begin
                            r <= 5'd0;
                            if (f == 4'd7) state <= S_POOL1;
                            else f <= f + 4'd1;
                        end else r <= r + 5'd1;
                    end else c <= c + 5'd1;
                end

                // --- POOL1: 2x2 Max Pooling -> 15x15x8 ---
                S_POOL1: begin
                    integer idx00 = f*900 + (r*2)*30 + (c*2);
                    integer idx01 = f*900 + (r*2)*30 + (c*2+1);
                    integer idx10 = f*900 + (r*2+1)*30 + (c*2);
                    integer idx11 = f*900 + (r*2+1)*30 + (c*2+1);
                    
                    reg signed [31:0] m0, m1, m_max;
                    m0 = (conv1_buf[idx00] > conv1_buf[idx01]) ? conv1_buf[idx00] : conv1_buf[idx01];
                    m1 = (conv1_buf[idx10] > conv1_buf[idx11]) ? conv1_buf[idx10] : conv1_buf[idx11];
                    m_max = (m0 > m1) ? m0 : m1;
                    
                    pool1_buf[f*225 + r*15 + c] <= m_max;

                    if (c == 5'd14) begin
                        c <= 5'd0;
                        if (r == 5'd14) begin
                            r <= 5'd0;
                            if (f == 4'd7) begin f <= 4'd0; state <= S_CONV2; end
                            else f <= f + 4'd1;
                        end else r <= r + 5'd1;
                    end else c <= c + 5'd1;
                end

                // --- CONV2: 3x3 Conv, 8 filters, 8 channels -> 13x13x8 ---
                S_CONV2: begin
                    acc = 32'sd0;
                    for (integer ch = 0; ch < 8; ch++) begin
                        for (integer kr = 0; kr < 3; kr++) begin
                            for (integer kc = 0; kc < 3; kc++) begin
                                integer pool_idx = ch*225 + (r+kr)*15 + (c+kc);
                                integer w_idx = f*72 + ch*9 + kr*3 + kc;
                                acc = acc + (pool1_buf[pool_idx] * $signed({24'b0, c2_w[w_idx]}));
                            end
                        end
                    end
                    // Accumulate for GAP (Global Average Pooling)
                    if (acc > 0) gap_sum[f] <= gap_sum[f] + (acc >>> 8);

                    if (c == 5'd12) begin
                        c <= 5'd0;
                        if (r == 5'd12) begin
                            r <= 5'd0;
                            if (f == 4'd7) state <= S_GAP;
                            else f <= f + 4'd1;
                        end else r <= r + 5'd1;
                    end else c <= c + 5'd1;
                end

                // --- GAP: Finalize Global Average Pooling (Divide by 169) ---
                S_GAP: begin
                    // Simplified: Just shift right by 8 to approximate division by 169 (169 ≈ 2^7.4)
                    // For exact division, use a divider IP, but shift is fine for INT8 CNN.
                    for (integer i = 0; i < 8; i++) gap_sum[i] <= gap_sum[i] >>> 8;
                    state <= S_DENSE;
                end

                // --- DENSE: Fully Connected Layer (8 -> 4) & Argmax ---
                S_DENSE: begin
                    reg signed [31:0] logits [0:3];
                    reg [1:0] best_cls;
                    reg signed [31:0] best_val;
                    
                    best_val = -32'd999999;
                    best_cls = 2'd0;
                    
                    for (integer cls = 0; cls < 4; cls++) begin
                        logits[cls] = 32'sd0;
                        for (integer i = 0; i < 8; i++) begin
                            logits[cls] = logits[cls] + (gap_sum[i] * $signed({24'b0, fc_w[cls*8 + i]}));
                        end
                        if (logits[cls] > best_val) begin
                            best_val = logits[cls];
                            best_cls = cls[1:0];
                        end
                    end
                    pred_class <= best_cls;
                    state <= S_DONE;
                end

                // --- DONE: Signal completion ---
                S_DONE: begin
                    done <= 1'b1;
                    if (!start) state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
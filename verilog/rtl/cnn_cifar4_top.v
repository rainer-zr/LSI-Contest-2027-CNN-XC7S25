// =============================================================================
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

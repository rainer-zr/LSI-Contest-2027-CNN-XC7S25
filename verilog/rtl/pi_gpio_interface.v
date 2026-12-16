// =============================================================================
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

// =============================================================================
// Module: tb_cnn_cifar4
// Description: Testbench for cnn_cifar4_top
// Simulates Raspberry Pi sending a 32x32x3 image and triggering inference.
// =============================================================================
`timescale 1ns / 1ps

module tb_cnn_cifar4;

    // 1. Declare Signals
    reg clk, rst_n, start, wr_en;
    reg [11:0] wr_addr;
    reg [7:0] wr_data;
    wire done;
    wire [1:0] pred_class;

    // 2. Instantiate DUT (Device Under Test)
    cnn_cifar4_top uut (
        .clk(clk), 
        .rst_n(rst_n), 
        .start(start),
        .wr_addr(wr_addr), 
        .wr_data(wr_data), 
        .wr_en(wr_en),
        .done(done), 
        .pred_class(pred_class)
    );

    // 3. Clock Generation (100 MHz -> Period 10ns)
    initial clk = 0;
    always #5 clk = ~clk;

    // 4. Stimulus / Test Sequence
    initial begin
        // Initialize signals
        rst_n = 0; start = 0; wr_en = 0; wr_addr = 0; wr_data = 0;
        
        // Reset FPGA
        #20 rst_n = 1;
        #20;

        // --- Simulate Raspberry Pi sending image data ---
        // We send 3072 bytes (32x32x3) of dummy data (value 128)
        $display("[%0t] Starting image transfer from Pi...", $time);
        for (integer i = 0; i < 3072; i = i + 1) begin
            @(posedge clk);
            wr_en = 1;
            wr_addr = i;
            wr_data = 8'd128; // Dummy pixel value (gray)
        end
        @(posedge clk);
        wr_en = 0;
        $display("[%0t] Image transfer complete. Buffer full.", $time);

        // --- Trigger CNN Inference ---
        #10;
        start = 1;
        @(posedge clk);
        start = 0;
        $display("[%0t] CNN Inference started.", $time);

        // --- Wait for Completion ---
        wait(done == 1);
        $display("[%0t] CNN Inference complete!", $time);
        $display("[%0t] Predicted Class: %d (0=Cat, 1=Dog, 2=Deer, 3=Horse)", $time, pred_class);
        
        // Keep simulation running a bit longer to see the 'done' pulse in waveform
        #50;
        $finish;
    end

endmodule

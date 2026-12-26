`timescale 1ns / 1ps
module tb_pe;
    reg clk = 0;
    reg rst_n = 0;
    reg signed [7:0] weight_in = 0;
    reg weight_load = 0;
    reg signed [7:0] act_in = 0;
    reg mac_en = 0;
    wire signed [31:0] result;
    wire result_valid;

    pe dut (
        .clk(clk), .rst_n(rst_n),
        .weight_in(weight_in), .weight_load(weight_load),
        .act_in(act_in), .mac_en(mac_en),
        .result(result), .result_valid(result_valid)
    );

    always #5 clk = ~clk;

    initial begin
        // Reset
        @(posedge clk); #1; rst_n = 1;

        // Load weight = 3
        weight_in = 8'sd3; weight_load = 1;
        @(posedge clk); #1; weight_load = 0;

        // Test 1: Signed negative MAC (-2 * 3 = -6)
        act_in = -8'sd2; mac_en = 1;
        @(posedge clk); #1; mac_en = 0;
        @(posedge clk); #1;
        if (result !== -32'sd6) begin
            $display("FAIL: expected -6, got %0d", result);
            $fatal(1);
        end

        // Test 2: Accumulate positive MAC (-6 + 4 * 3 = +6)
        act_in = 8'sd4; mac_en = 1;
        @(posedge clk); #1; mac_en = 0;
        @(posedge clk); #1;
        if (result !== 32'sd6) begin
            $display("FAIL: expected 6, got %0d", result);
            $fatal(1);
        end

        $display("PASS: pe.v signed INT8 MAC (-2*3=-6, +4*3=+6)");
        $finish;
    end
endmodule

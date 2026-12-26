`timescale 1ns / 1ps

module tb_systolic_array;
    localparam N = 4;

    reg clk = 0;
    reg rst_n = 0;
    reg tile_clear = 0;
    reg weight_load = 0;
    reg mac_en = 0;
    reg tile_acc_en = 0;
    reg final_tile = 0;
    reg relu_en = 1;
    reg [4:0] shift_amt = 5'd1;

    reg [N*N*8-1:0] weights_flat = 0;
    reg [N*8-1:0]   act_in_flat  = 0;
    reg [N*32-1:0]  bias_flat    = 0;

    wire [N*32-1:0] col_acc_flat;
    wire [N*8-1:0]  out_int8_flat;
    wire            out_valid;

    systolic_array #(.N(N)) dut (
        .clk(clk), .rst_n(rst_n), .tile_clear(tile_clear),
        .weight_load(weight_load), .mac_en(mac_en),
        .tile_acc_en(tile_acc_en), .final_tile(final_tile),
        .relu_en(relu_en), .shift_amt(shift_amt),
        .weights_flat(weights_flat), .act_in_flat(act_in_flat),
        .bias_flat(bias_flat), .col_acc_flat(col_acc_flat),
        .out_int8_flat(out_int8_flat), .out_valid(out_valid)
    );

    always #5 clk = ~clk;

    task set_w;
        input integer r, c;
        input signed [7:0] val;
        begin
            weights_flat[((r * N + c) * 8) +: 8] = val;
        end
    endtask

    task set_act;
        input integer r;
        input signed [7:0] val;
        begin
            act_in_flat[(r * 8) +: 8] = val;
        end
    endtask

    task set_bias;
        input integer c;
        input signed [31:0] val;
        begin
            bias_flat[(c * 32) +: 32] = val;
        end
    endtask

    reg signed [31:0] acc0, acc1, acc2, acc3;
    reg signed [7:0]  y0, y1, y2, y3;

    initial begin
        // Reset
        @(posedge clk); #1; rst_n = 1;

        // ---------------- TILE 1 (final_tile = 0) ----------------
        // act = [2, -3, 1, 4]
        set_act(0,  8'sd2); set_act(1, -8'sd3); set_act(2,  8'sd1); set_act(3,  8'sd4);
        // Col 0: [-5, 2, 1, -3] -> -27 (negative partial sum must survive!)
        set_w(0,0,-8'sd5); set_w(1,0, 8'sd2); set_w(2,0, 8'sd1); set_w(3,0,-8'sd3);
        // Col 1: [1, -2, 3, -4] -> -5
        set_w(0,1, 8'sd1); set_w(1,1,-8'sd2); set_w(2,1, 8'sd3); set_w(3,1,-8'sd4);
        // Col 2: [2, 1, 2, 1]   -> +7
        set_w(0,2, 8'sd2); set_w(1,2, 8'sd1); set_w(2,2, 8'sd2); set_w(3,2, 8'sd1);
        // Col 3: [-4, 3, -2, -1] -> -23
        set_w(0,3,-8'sd4); set_w(1,3, 8'sd3); set_w(2,3,-8'sd2); set_w(3,3,-8'sd1);

        weight_load = 1; @(posedge clk); #1; weight_load = 0;
        mac_en = 1;      @(posedge clk); #1; mac_en = 0;
        @(posedge clk); #1; // Wait 1 cycle for PE result latch
        tile_acc_en = 1; final_tile = 0; @(posedge clk); #1; tile_acc_en = 0;

        acc0 = $signed(col_acc_flat[0*32 +: 32]);
        acc1 = $signed(col_acc_flat[1*32 +: 32]);
        acc2 = $signed(col_acc_flat[2*32 +: 32]);
        acc3 = $signed(col_acc_flat[3*32 +: 32]);
        if (acc0 !== -32'sd27 || acc1 !== -32'sd5 || acc2 !== 32'sd7 || acc3 !== -32'sd23) begin
            $display("FAIL Tile 1 partial sums: got [%0d, %0d, %0d, %0d]", acc0, acc1, acc2, acc3);
            $fatal(1);
        end

        // Clear PE accumulators only (keep INT32 col_acc intact)
        tile_clear = 1; @(posedge clk); #1; tile_clear = 0;

        // ---------------- TILE 2 (final_tile = 1) ----------------
        // act = [3, 2, 1, 5]
        set_act(0, 8'sd3); set_act(1, 8'sd2); set_act(2, 8'sd1); set_act(3, 8'sd5);
        // Col 0: [10, 5, 2, 4] -> +62; total = -27+62 = +35; +bias(5) = 40; >>>1 = 20
        set_w(0,0, 8'sd10); set_w(1,0, 8'sd5); set_w(2,0, 8'sd2); set_w(3,0, 8'sd4);
        // Col 1: [1, 0, -1, 0] -> +2;  total = -5+2   = -3;  +bias(1) = -2 -> ReLU = 0
        set_w(0,1, 8'sd1);  set_w(1,1, 8'sd0); set_w(2,1,-8'sd1); set_w(3,1, 8'sd0);
        // Col 2: [2, 2, 2, 2]  -> +22; total = 7+22   = +29; +bias(3) = 32; >>>1 = 16
        set_w(0,2, 8'sd2);  set_w(1,2, 8'sd2); set_w(2,2, 8'sd2); set_w(3,2, 8'sd2);
        // Col 3: [1, 1, 1, 1]  -> +11; total = -23+11 = -12; +bias(2) = -10 -> ReLU = 0
        set_w(0,3, 8'sd1);  set_w(1,3, 8'sd1); set_w(2,3, 8'sd1); set_w(3,3, 8'sd1);

        set_bias(0, 32'sd5); set_bias(1, 32'sd1); set_bias(2, 32'sd3); set_bias(3, 32'sd2);

        weight_load = 1; @(posedge clk); #1; weight_load = 0;
        mac_en = 1;      @(posedge clk); #1; mac_en = 0;
        @(posedge clk); #1;
        tile_acc_en = 1; final_tile = 1; @(posedge clk); #1; tile_acc_en = 0; final_tile = 0;

        y0 = $signed(out_int8_flat[0*8 +: 8]);
        y1 = $signed(out_int8_flat[1*8 +: 8]);
        y2 = $signed(out_int8_flat[2*8 +: 8]);
        y3 = $signed(out_int8_flat[3*8 +: 8]);

        if (!out_valid || y0 !== 8'sd20 || y1 !== 8'sd0 || y2 !== 8'sd16 || y3 !== 8'sd0) begin
            $display("FAIL Tile 2 VPU output: valid=%0b got [%0d, %0d, %0d, %0d]", out_valid, y0, y1, y2, y3);
            $fatal(1);
        end

        $display("PASS: 4x4 tiled systolic_array + INT32 holding regs + final_tile VPU -> [%0d, %0d, %0d, %0d]", y0, y1, y2, y3);
        $finish;
    end
endmodule

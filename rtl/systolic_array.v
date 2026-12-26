`timescale 1ns / 1ps
`default_nettype none

module systolic_array #(
    parameter N = 4
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  tile_clear,     // Clears PE accs between tiles; keeps INT32 col_acc
    input  wire                  weight_load,
    input  wire                  mac_en,
    input  wire                  tile_acc_en,    // Adds current tile col sums into INT32 holding regs
    input  wire                  final_tile,     // 1 = run Bias -> ReLU -> Shift VPU exit
    input  wire                  relu_en,
    input  wire [4:0]            shift_amt,
    input  wire [N*N*8-1:0]      weights_flat,   // Signed INT8 weights [r*N + c]
    input  wire [N*8-1:0]        act_in_flat,    // Signed INT8 activations [r]
    input  wire [N*32-1:0]       bias_flat,      // Signed INT32 biases [c]
    output wire [N*32-1:0]       col_acc_flat,   // Exposed INT32 column holding registers
    output wire [N*8-1:0]        out_int8_flat,  // Final quantized INT8 outputs [c]
    output reg                   out_valid
);

    wire pe_rst_n = rst_n & ~tile_clear;
    wire signed [31:0] pe_res [0:N-1][0:N-1];
    wire               pe_val [0:N-1][0:N-1];

    genvar r, c;
    generate
        for (r = 0; r < N; r = r + 1) begin : gen_row
            for (c = 0; c < N; c = c + 1) begin : gen_col
                pe u_pe (
                    .clk          (clk),
                    .rst_n        (pe_rst_n),
                    .weight_in    ($signed(weights_flat[((r * N + c) * 8) +: 8])),
                    .weight_load  (weight_load),
                    .act_in       ($signed(act_in_flat[(r * 8) +: 8])),
                    .mac_en       (mac_en),
                    .result       (pe_res[r][c]),
                    .result_valid (pe_val[r][c])
                );
            end
        end
    endgenerate

    // 4 INT32 Column Holding Registers + final_tile VPU (Bias -> ReLU -> Bit-Shift -> INT8 clamp)
    generate
        for (c = 0; c < N; c = c + 1) begin : gen_vpu
            reg signed [31:0] col_sum;
            reg signed [31:0] col_acc_reg;
            reg signed [7:0]  col_out_reg;
            reg signed [31:0] v_sum;
            reg signed [31:0] v_bias;
            reg signed [31:0] v_relu;
            reg signed [31:0] v_shift;
            integer k;

            always @(*) begin
                col_sum = 32'sd0;
                for (k = 0; k < N; k = k + 1) begin
                    col_sum = col_sum + pe_res[k][c];
                end
            end

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    col_acc_reg <= 32'sd0;
                    col_out_reg <= 8'sd0;
                end else if (tile_acc_en) begin
                    v_sum = col_acc_reg + col_sum;
                    if (final_tile) begin
                        v_bias  = v_sum + $signed(bias_flat[(c * 32) +: 32]);
                        v_relu  = (relu_en && (v_bias < 32'sd0)) ? 32'sd0 : v_bias;
                        v_shift = v_relu >>> shift_amt;
                        if (v_shift > 32'sd127)
                            col_out_reg <= 8'sd127;
                        else if (v_shift < -32'sd128)
                            col_out_reg <= -8'sd128;
                        else
                            col_out_reg <= v_shift[7:0];
                        col_acc_reg <= 32'sd0; // Clear holding reg for next matrix pass
                    end else begin
                        col_acc_reg <= v_sum;  // Keep raw signed INT32 partial sum (no early ReLU)
                    end
                end
            end

            assign col_acc_flat[(c * 32) +: 32]  = col_acc_reg;
            assign out_int8_flat[(c * 8) +: 8]   = col_out_reg;
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            out_valid <= 1'b0;
        else
            out_valid <= tile_acc_en & final_tile;
    end

endmodule
`default_nettype wire

//===================================================================
//  File: rtl/pe.v
//  Description: Weight-stationary MAC Processing Element (PE)
//               Signed INT8 x INT8 -> Signed INT32 accumulation.
//               Supports weight load enable and signed arithmetic.
//===================================================================

`timescale 1ns / 1ps
`default_nettype none

module pe (
    input  wire               clk,          // System clock
    input  wire               rst_n,        // Asynchronous active‑low reset

    // Weight interface
    input  wire signed [7:0]  weight_in,    // Weight input (signed 8‑bit)
    input  wire               weight_load,  // Load weight when asserted

    // Activation interface
    input  wire signed [7:0]  act_in,       // Activation input (signed 8‑bit)
    input  wire               mac_en,       // Enable MAC operation when asserted

    // Result interface
    output reg  signed [31:0] result,       // Accumulated result (signed 32‑bit)
    output reg                result_valid  // Result valid flag
);

    // ----------------------------------------------------------------
    // Internal registers
    // ----------------------------------------------------------------
    reg signed [7:0]  weight_reg;   // Stored weight (weight‑stationary)
    reg signed [31:0] acc_reg;      // Accumulator (signed 32‑bit)

    // ----------------------------------------------------------------
    // Weight loading (weight‑stationary)
    // ----------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_reg <= 8'sd0;
        end else if (weight_load) begin
            weight_reg <= weight_in;
        end
    end

    // ----------------------------------------------------------------
    // MAC operation
    //   product = weight * activation  (8b x 8b = 16b signed)
    //   acc    = acc + product (extended to 32b)
    // ----------------------------------------------------------------
    wire signed [15:0] product = weight_reg * act_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= 32'sd0;
        end else if (mac_en) begin
            acc_reg <= acc_reg + {{16{product[15]}}, product}; // sign‑extend to 32b
        end
    end

    // ----------------------------------------------------------------
    // Result latching
    //   The accumulated value is presented on 'result' each cycle.
    //   'result_valid' is asserted when the accumulator holds a
    //   meaningful value (i.e., after at least one MAC cycle).
    // ----------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            result       <= 32'sd0;
            result_valid <= 1'b0;
        end else begin
            result       <= acc_reg;
            result_valid <= mac_en;   // valid when MAC is active
        end
    end

endmodule
`default_nettype wire

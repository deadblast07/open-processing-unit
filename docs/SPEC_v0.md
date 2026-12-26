# SPEC v0: 4x4 INT32 Dataflow and Control Specification

## 1. 4x4 Dataflow
- Computation is organized into 4x4 tiles of signed 32-bit integers (INT32).
- Each tile processes 16 values through a fixed-function dataflow pipeline involving accumulation, bias addition, activation, and scaling.
- The dataflow is stream-oriented, with inputs and outputs transferred in 4-element column chunks.

## 2. Column Holding Registers
- Four INT32 column holding registers (CHR0, CHR1, CHR2, CHR3) are provided.
- Each register holds one column (4 values, 32 bits each) of the current tile’s accumulator state.
- Registers are latched at tile boundaries and serve as the source/destination for bias, ReLU, and shift operations.

## 3. Bias → ReLU → Bit-Shift Execution Rule
- The pipeline sequence **Bias → ReLU → Bit-Shift executes if and only if `final_tile = 1`**.
- When `final_tile ≠ 1`, the entire bias/ReLU/shift chain is bypassed (registers hold raw accumulation results).
- `final_tile` is a single-bit control signal asserted by the tile scheduler for the last tile of a layer/feature map.
- This guard prevents intermediate activation/shift distortion in non-final tiles and ensures correct final result formation.

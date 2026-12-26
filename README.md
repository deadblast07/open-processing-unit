# Open Processing Unit (OPU v0)

Minimal, runnable prototype of a **4×4 weight-stationary INT8 → INT32 systolic array accelerator** with an AI-readable blueprint (`blueprints/opu_v0.json`), cycle-accurate Python simulator, and verified Verilog RTL.

## Architecture

```text
   INT8 Activations [r=0..3]
              │
              ▼
  ┌─────────────────────────┐
  │  4×4 Systolic Array     │  ◄── Signed INT8 Weights (weight-stationary)
  │  (16× rtl/pe.v)         │      Product: INT8 × INT8 → INT32 accumulate
  └───────────┬─────────────┘
              │  4 column partial sums (signed INT32)
              ▼
  ┌─────────────────────────┐
  │  4× INT32 Holding Regs  │  ◄── final_tile = 0: accumulate only (no early ReLU)
  └───────────┬─────────────┘
              │  final_tile = 1
              ▼
  ┌─────────────────────────┐
  │  VPU Exit               │      Bias (INT32) → ReLU → >>> shift → INT8 clamp
  └───────────┬─────────────┘
              ▼
    Quantized INT8 Outputs [c=0..3]
```

**Core design rule:** `Bias → ReLU → Right Bit-Shift → INT8 clamp` only executes when `final_tile = 1`, keeping raw signed INT32 partial sums intact across tiled matrix passes.

## Quickstart (3 Commands)

Requires `python3` + `numpy` and Icarus Verilog (`iverilog`).

```bash
python3 sim/test_model.py
iverilog -o rtl/pe.vvp rtl/pe.v rtl/tb_pe.v && vvp rtl/pe.vvp
iverilog -o rtl/sa.vvp rtl/pe.v rtl/systolic_array.v rtl/tb_systolic_array.v && vvp rtl/sa.vvp
```

### Verified v0.1 Output

```text
SUCCESS: Quantized INT8 2-layer MLP matches NumPy 100% bit-exact!
PASS: pe.v signed INT8 MAC (-2*3=-6, +4*3=+6)
PASS: 4x4 tiled systolic_array + INT32 holding regs + final_tile VPU -> [20, 0, 16, 0]
```

## Repository Layout

```text
open-processing-unit/
├── README.md              # Block diagram and quickstart
├── LICENSE                # MIT
├── blueprints/
│   └── opu_v0.json        # 4×4 INT8→INT32 machine-readable config
├── docs/
│   └── SPEC_v0.md         # Dataflow, bit-widths, and final_tile rule
├── prototypes/            # Gate-level Digital (.dig) proofs of concept
├── sim/
│   ├── opu_sim.py         # Tiled Python simulator + cycle/SRAM counters
│   └── test_model.py      # INT8 2-layer MLP bit-exact check vs NumPy
└── rtl/
    ├── pe.v               # Signed INT8×INT8→INT32 weight-stationary MAC PE
    ├── tb_pe.v            # PE signed arithmetic testbench
    ├── systolic_array.v   # Parameterized N×N array + holding regs + VPU
    └── tb_systolic_array.v# 2-tile 4×4 signed matmul + final_tile testbench
```

## License

MIT — see [LICENSE](LICENSE).

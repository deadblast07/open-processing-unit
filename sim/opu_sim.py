#!/usr/bin/env python3
import json
import sys
from pathlib import Path

class OPUSimulator:
    def __init__(self, blueprint_path):
        with open(blueprint_path, 'r') as f:
            self.bp = json.load(f)
        
        self.num_rows = self.bp.get("num_rows", self.bp.get("rows"))
        self.num_cols = self.bp.get("num_cols", self.bp.get("cols"))
        
        if self.num_rows is None or self.num_cols is None:
            if isinstance(self.bp, list):
                self.num_rows = len(self.bp)
                self.num_cols = len(self.bp[0]) if self.num_rows > 0 and isinstance(self.bp[0], list) else 0
            else:
                self.num_rows = 16
                self.num_cols = 16

        self.sram_size = self.bp.get("sram_size", self.bp.get("sram_bytes", 65536))
        
        # Memory structures
        self.sram = bytearray(self.sram_size)
        
        # Processing Element Array: num_rows x num_cols
        # Each PE holds an INT32 accumulator/holding register
        self.pe_matrix = [[0 for _ in range(self.num_cols)] for _ in range(self.num_rows)]
        
        # Counters
        self.cycle_count = 0
        self.sram_bytes_read = 0
        self.sram_bytes_written = 0

    def load_weights_and_inputs(self, weights: list, inputs: list, weight_addr=0, input_addr=1024):
        """Helper to load data into SRAM for simulation."""
        # Simple representation: list of ints
        w_bytes = bytearray()
        for w in weights:
            w_bytes.extend(int(w).to_bytes(4, byteorder='little', signed=True))
        
        i_bytes = bytearray()
        for i in inputs:
            i_bytes.extend(int(i).to_bytes(4, byteorder='little', signed=True))
            
        self.sram[weight_addr:weight_addr+len(w_bytes)] = w_bytes
        self.sram_bytes_written += len(w_bytes)
        
        self.sram[input_addr:input_addr+len(i_bytes)] = i_bytes
        self.sram_bytes_written += len(i_bytes)

    def read_sram_int32(self, addr):
        self.sram_bytes_read += 4
        val_bytes = self.sram[addr:addr+4]
        return int.from_bytes(val_bytes, byteorder='little', signed=True)

    def write_sram_int32(self, addr, val):
        self.sram_bytes_written += 4
        val_bytes = int(val).to_bytes(4, byteorder='little', signed=True)
        self.sram[addr:addr+4] = val_bytes

    def execute_tiled_matmul(self, tile_M, tile_K, tile_N, A_addr, B_addr, C_addr):
        """
        Executes a tiled matrix multiplication using the PE array and INT32 holding registers.
        C = A * B
        A: M x K, B: K x N, C: M x N
        """
        # Clear PEs (holding registers)
        for r in range(self.num_rows):
            for c in range(self.num_cols):
                self.pe_matrix[r][c] = 0

        # Perform tiled matmul
        # For simplicity, assume tile dimensions fit within num_rows x num_cols
        assert tile_M <= self.num_rows and tile_N <= self.num_cols

        # Cycle for loading, computing, and storing
        # Matrix A is M x K, Matrix B is K x N
        for k in range(tile_K):
            for m in range(tile_M):
                for n in range(tile_N):
                    # Addresses for A(m, k) and B(k, n)
                    a_offset = A_addr + (m * tile_K + k) * 4
                    b_offset = B_addr + (k * tile_N + n) * 4
                    
                    val_a = self.read_sram_int32(a_offset)
                    val_b = self.read_sram_int32(b_offset)
                    
                    # Accumulate in PE holding register
                    self.pe_matrix[m][n] += val_a * val_b
                    self.cycle_count += 1  # 1 cycle per MAC operation in simplified model

        # Write results back to SRAM
        for m in range(tile_M):
            for n in range(tile_N):
                c_offset = C_addr + (m * tile_N + n) * 4
                self.write_sram_int32(c_offset, self.pe_matrix[m][n])
                self.cycle_count += 1 # 1 cycle per writeback

    def final_tile_vpu_exit(self, C_addr, tile_M, tile_N, bias=0, relu=True):
        """
        Applies final tile VPU operations (e.g., bias addition, ReLU) and exits.
        """
        for m in range(tile_M):
            for n in range(tile_N):
                c_offset = C_addr + (m * tile_N + n) * 4
                val = self.read_sram_int32(c_offset)
                
                # VPU operations
                val += bias
                if relu and val < 0:
                    val = 0
                    
                self.write_sram_int32(c_offset, val)
                self.cycle_count += 1  # VPU cycle

    def run_program(self, instructions):
        for inst in instructions:
            op = inst["op"]
            if op == "matmul":
                self.execute_tiled_matmul(
                    inst["tile_M"], inst["tile_K"], inst["tile_N"],
                    inst["A_addr"], inst["B_addr"], inst["C_addr"]
                )
            elif op == "final_tile_vpu":
                self.final_tile_vpu_exit(
                    inst["C_addr"], inst["tile_M"], inst["tile_N"],
                    inst.get("bias", 0), inst.get("relu", True)
                )
            else:
                raise ValueError(f"Unknown instruction: {op}")

    def get_stats(self):
        return {
            "cycle_count": self.cycle_count,
            "sram_bytes_read": self.sram_bytes_read,
            "sram_bytes_written": self.sram_bytes_written,
            "sram_bytes_total_traffic": self.sram_bytes_read + self.sram_bytes_written
        }


if __name__ == "__main__":
    blueprint_path = Path("blueprints/opu_v0.json")
    if not blueprint_path.exists():
        print(f"Blueprint not found at {blueprint_path}", file=sys.stderr)
        sys.exit(1)

    sim = OPUSimulator(blueprint_path)
    
    # Example test run: 2x2 matrix multiply
    # A = [[1, 2], [3, 4]]
    # B = [[5, 6], [7, 8]]
    # C = A * B = [[19, 22], [43, 50]]
    sim.load_weights_and_inputs([5, 6, 7, 8], [1, 2, 3, 4], weight_addr=0, input_addr=64)
    
    program = [
        {
            "op": "matmul",
            "tile_M": 2,
            "tile_K": 2,
            "tile_N": 2,
            "A_addr": 64,
            "B_addr": 0,
            "C_addr": 128
        },
        {
            "op": "final_tile_vpu",
            "tile_M": 2,
            "tile_N": 2,
            "C_addr": 128,
            "bias": 1,
            "relu": True
        }
    ]
    
    sim.run_program(program)
    print("Simulation stats:", sim.get_stats())

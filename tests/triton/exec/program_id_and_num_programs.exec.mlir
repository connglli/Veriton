// Upstream Triton executable test: program_id / num_programs 3D grid indexing
// Verifies 0 <= pid < num_programs invariant and linear tile offset computation
// across veriton-exec and automatic veriton-eval witness cross-check.
// CHECK: Status: UB-free
module {
  tt.func public @grid_linear_id() -> (i32, i1) {
    %px = tt.get_program_id x : i32
    %py = tt.get_program_id y : i32
    %nx = tt.get_num_programs x : i32
    %ny = tt.get_num_programs y : i32
    %c0 = arith.constant 0 : i32
    %in_x = arith.cmpi slt, %px, %nx : i32
    %in_y = arith.cmpi slt, %py, %ny : i32
    %ge_x = arith.cmpi sge, %px, %c0 : i32
    %ge_y = arith.cmpi sge, %py, %c0 : i32
    %a0 = arith.andi %in_x, %in_y : i1
    %a1 = arith.andi %ge_x, %ge_y : i1
    %ok = arith.andi %a0, %a1 : i1
    %row = arith.muli %py, %nx : i32
    %lin = arith.addi %row, %px : i32
    tt.return %lin, %ok : i32, i1
  }
}

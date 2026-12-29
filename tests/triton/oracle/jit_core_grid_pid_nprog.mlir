// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (3D program_id and num_programs)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --grid=1,1,1 --arg=0=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_grid_pid_nprog(%out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %v = arith.constant 100000 : i32
    %v_0 = arith.constant 10000 : i32
    %v_1 = arith.constant 1000 : i32
    %v_2 = arith.constant 100 : i32
    %v_3 = arith.constant 10 : i32
    %px = tt.get_program_id x : i32
    %py = tt.get_program_id y : i32
    %pz = tt.get_program_id z : i32
    %nx = tt.get_num_programs x : i32
    %ny = tt.get_num_programs y : i32
    %nz = tt.get_num_programs z : i32
    %v_4 = arith.muli %py, %v_3 : i32
    %v_5 = arith.addi %px, %v_4 : i32
    %v_6 = arith.muli %pz, %v_2 : i32
    %v_7 = arith.addi %v_5, %v_6 : i32
    %v_8 = arith.muli %nx, %v_1 : i32
    %v_9 = arith.addi %v_7, %v_8 : i32
    %v_10 = arith.muli %ny, %v_0 : i32
    %v_11 = arith.addi %v_9, %v_10 : i32
    %v_12 = arith.muli %nz, %v : i32
    %v_13 = arith.addi %v_11, %v_12 : i32
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %1 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %2 = tt.addptr %1, %0 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %3 = tt.splat %v_13 : i32 -> tensor<4xi32>
    %4 = arith.addi %3, %0 : tensor<4xi32>
    tt.store %2, %4 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

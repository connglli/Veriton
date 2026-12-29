// Upstream Triton regression: python/test/unit/language/test_core.py (test_for_loop_operand_signedness)
// 3-way check on uint8(200) upper bound: GPU vs veriton-eval, GPU --diff vs extsi bug, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i8:[200] --arg=1=buf:i32:1 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/for_loop_u8_upper_extsi.tgt.mlir --arg=0=buf:i8:[200] --arg=1=buf:i32:1 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv --unroll=4 %s %S/for_loop_u8_upper_extsi.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_u8_ub(%ub_ptr: !tt.ptr<i8>, %out_ptr: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ub8 = tt.load %ub_ptr : !tt.ptr<i8>
    %ub = arith.extui %ub8 : i8 to i32
    %c4 = arith.constant 4 : i32
    %lim = arith.minsi %ub, %c4 : i32
    %res = scf.for %i = %c0 to %lim step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %c1 : i32
      scf.yield %n : i32
    }
    tt.store %out_ptr, %res : !tt.ptr<i32>
    tt.return
  }
}

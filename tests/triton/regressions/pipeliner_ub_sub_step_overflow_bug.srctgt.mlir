// Upstream Triton regression: test/TritonGPU/loop-pipeline-combine-waits.mlir
// Computing pipelined bound ub - 1 overflows signed i32 when ub = INT_MIN (0x80000000 -> 0x7fffffff),
// turning a 0-trip loop [INT_MAX-1, INT_MIN) into a 1-trip loop [INT_MAX-1, INT_MAX).
// TEST-ARGS: --unroll=4
// ERROR: Value mismatch
module {
  tt.func public @src(%ub: i32, %k: i32) -> i32 {
    %lb = arith.constant 2147483646 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %k : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%ub: i32, %k: i32) -> i32 {
    %lb = arith.constant 2147483646 : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %ub_pipe = arith.subi %ub, %c1 : i32
    %main = scf.for %i = %lb to %ub_pipe step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %k : i32
      scf.yield %n : i32
    }
    %has_any = arith.cmpi slt, %lb, %ub : i32
    %res = scf.if %has_any -> (i32) {
      %n = arith.addi %main, %k : i32
      scf.yield %n : i32
    } else {
      scf.yield %main : i32
    }
    tt.return %res : i32
  }
}

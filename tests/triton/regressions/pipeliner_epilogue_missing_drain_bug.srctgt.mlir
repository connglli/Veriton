// Upstream Triton regression: python/test/unit/language/test_pipeliner.py (test_pipeline_epilogue)
// Dropping the epilogue drain step after a 1-stage pipelined loop loses the final iteration.
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %res = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %pi = tt.addptr %p, %i : !tt.ptr<i32>, i32
      %v = tt.load %pi : !tt.ptr<i32>
      %n = arith.addi %acc, %v : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %v0 = tt.load %p : !tt.ptr<i32>
    %res:2 = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0, %cur = %v0) -> (i32, i32) : i32 {
      %na = arith.addi %acc, %cur : i32
      %ni = arith.addi %i, %c1 : i32
      %pi = tt.addptr %p, %ni : !tt.ptr<i32>, i32
      %nv = tt.load %pi : !tt.ptr<i32>
      scf.yield %na, %nv : i32, i32
    }
    tt.return %res#0 : i32
  }
}

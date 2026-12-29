// Upstream Triton regression: python/test/unit/language/test_pipeliner.py (test_conditional_store_pipeline)
// Speculating a conditional store out of scf.if introduces OOB write UB when cond is false.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%idx_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>, %cond: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    scf.for %i = %c0 to %c3 step %c1 : i32 {
      %ip = tt.addptr %idx_ptr, %i : !tt.ptr<i32>, i32
      %idx = tt.load %ip : !tt.ptr<i32>
      scf.if %cond {
        %op = tt.addptr %out_ptr, %idx : !tt.ptr<i32>, i32
        %v = arith.addi %i, %c1 : i32
        tt.store %op, %v : !tt.ptr<i32>
      }
    }
    tt.return
  }

  tt.func public @tgt(%idx_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>, %cond: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    scf.for %i = %c0 to %c3 step %c1 : i32 {
      %ip = tt.addptr %idx_ptr, %i : !tt.ptr<i32>, i32
      %idx = tt.load %ip : !tt.ptr<i32>
      %op = tt.addptr %out_ptr, %idx : !tt.ptr<i32>, i32
      %v = arith.addi %i, %c1 : i32
      tt.store %op, %v : !tt.ptr<i32>
    }
    tt.return
  }
}

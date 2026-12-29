// Upstream Triton regression: python/test/unit/language/test_core.py (issue #4883)
// Early-return conditional guard around post-atomic store must not be dropped.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%sem: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %prev = tt.atomic_rmw add, acq_rel, gpu, %sem, %c1 : (!tt.ptr<i32>, i32) -> i32
    %next = arith.addi %prev, %c1 : i32
    %done = arith.cmpi eq, %next, %c4 : i32
    scf.if %done {
      tt.store %out, %prev : !tt.ptr<i32>
    }
    tt.return
  }

  tt.func public @tgt(%sem: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    %prev = tt.atomic_rmw add, acq_rel, gpu, %sem, %c1 : (!tt.ptr<i32>, i32) -> i32
    tt.store %out, %prev : !tt.ptr<i32>
    tt.return
  }
}

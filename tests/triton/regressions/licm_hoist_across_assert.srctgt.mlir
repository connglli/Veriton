// Upstream Triton regression: test/Triton/loop-invariant-code-motion.mlir (@cannot_hoist_with_assert_in_loop)
// Hoisting a load above a dynamic-bound loop with tt.assert speculatively reads memory when lb >= ub.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%ptr: !tt.ptr<i32>, %lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cmp = arith.cmpi sge, %ub, %lb : i32
    %res = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      tt.assert %cmp, "cond must be true" : i1
      %v = tt.load %ptr : !tt.ptr<i32>
      %n = arith.addi %acc, %v : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%ptr: !tt.ptr<i32>, %lb: i32, %ub: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cmp = arith.cmpi sge, %ub, %lb : i32
    %v = tt.load %ptr : !tt.ptr<i32>
    %res = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      tt.assert %cmp, "cond must be true" : i1
      %n = arith.addi %acc, %v : i32
      scf.yield %n : i32
    }
    tt.return %res : i32
  }
}

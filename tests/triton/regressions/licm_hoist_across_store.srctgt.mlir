// Upstream Triton regression: test/Triton/loop-invariant-code-motion.mlir (@cannot_hoist_with_store_in_loop)
// Hoisting a load across an aliasing store inside scf.for reads a stale value on later iterations.
// ERROR: Value mismatch
module {
  tt.func public @src(%ptr: !tt.ptr<i32>, %x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %v = tt.load %ptr : !tt.ptr<i32>
      %n = arith.addi %acc, %v : i32
      tt.store %ptr, %x : !tt.ptr<i32>
      scf.yield %n : i32
    }
    tt.return %res : i32
  }

  tt.func public @tgt(%ptr: !tt.ptr<i32>, %x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %v = tt.load %ptr : !tt.ptr<i32>
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %v : i32
      tt.store %ptr, %x : !tt.ptr<i32>
      scf.yield %n : i32
    }
    tt.return %res : i32
  }
}

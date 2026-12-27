// Verify store-to-load forwarding is preserved across a pure scf.if that does
// not modify global memory, allowing syntactic fast-path proof (0 solver calls).
// RUN: %veriton-tv --smt-stats %s | grep -q "syntactic_fastpath=yes"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%p: !tt.ptr<i32>, %x: i32, %cond: i1) -> i32 {
    %old = tt.load %p : !tt.ptr<i32>
    tt.store %p, %x : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = scf.if %cond -> (i32) {
      scf.yield %c1 : i32
    } else {
      scf.yield %c2 : i32
    }
    %v = tt.load %p : !tt.ptr<i32>
    %r0 = arith.addi %v, %k : i32
    %r = arith.addi %r0, %old : i32
    tt.return %r : i32
  }

  tt.func @tgt(%p: !tt.ptr<i32>, %x: i32, %cond: i1) -> i32 {
    %old = tt.load %p : !tt.ptr<i32>
    tt.store %p, %x : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %k = scf.if %cond -> (i32) {
      scf.yield %c1 : i32
    } else {
      scf.yield %c2 : i32
    }
    %r0 = arith.addi %x, %k : i32
    %r = arith.addi %r0, %old : i32
    tt.return %r : i32
  }
}

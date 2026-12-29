// Upstream Triton regression: test/Triton/reorder-broadcast.mlir
// Hoisting a trapping divsi above a mask/select that guards divisor == 0 introduces UB.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x: i32, %d: i32) -> tensor<4xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %nz = arith.cmpi ne, %d, %c0 : i32
    %safe_d = arith.select %nz, %d, %c1 : i32
    %q = arith.divsi %x, %safe_d : i32
    %r = tt.splat %q : i32 -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @tgt(%x: i32, %d: i32) -> tensor<4xi32> {
    %c0 = arith.constant 0 : i32
    %nz = arith.cmpi ne, %d, %c0 : i32
    %q = arith.divsi %x, %d : i32
    %sel = arith.select %nz, %q, %x : i32
    %r = tt.splat %sel : i32 -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}

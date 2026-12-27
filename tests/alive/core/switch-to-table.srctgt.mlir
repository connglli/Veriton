// Ported from Alive2: alive-tv/switch-to-table.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%c: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %v0 = arith.constant 33 : i32
    %v1 = arith.constant 2 : i32
    %v2 = arith.constant 5 : i32
    %v3 = arith.constant 1 : i32
    %eq0 = arith.cmpi eq, %c, %c0 : i32
    cf.cond_br %eq0, ^ret(%v0 : i32), ^chk1
  ^chk1:
    %eq1 = arith.cmpi eq, %c, %c1 : i32
    cf.cond_br %eq1, ^ret(%v1 : i32), ^chk2
  ^chk2:
    %eq2 = arith.cmpi eq, %c, %c2 : i32
    cf.cond_br %eq2, ^ret(%v2 : i32), ^chk3
  ^chk3:
    %eq3 = arith.cmpi eq, %c, %c3 : i32
    cf.cond_br %eq3, ^ret(%v3 : i32), ^ret(%c0 : i32)
  ^ret(%rv: i32):
    tt.return %rv : i32
  }
  tt.func public @tgt(%c: i32) -> i32 {
    %c3 = arith.constant 3 : i32
    %in_rng = arith.cmpi ule, %c, %c3 : i32
    %r = scf.if %in_rng -> (i32) {
      %tbl = arith.constant dense<[33, 2, 5, 1]> : tensor<4xi32>
      %idx = tt.splat %c : i32 -> tensor<1xi32>
      %g = tt.gather %tbl[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
      %val = tt.unsplat %g : tensor<1xi32>
      scf.yield %val : i32
    } else {
      %c0 = arith.constant 0 : i32
      scf.yield %c0 : i32
    }
    tt.return %r : i32
  }
}

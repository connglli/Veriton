// Upstream Triton valid pass suite: test/TritonGPU/combine-select-if.mlir & combine.mlir
// Verifies tritongpu-combine-tensor-select-and-if and tritongpu-remove-layout-conversions.
// RUN: %veriton-tv --passes=tritongpu-combine-tensor-select-and-if %s > %t.1
// RUN: grep -q "0 incorrect transformations" %t.1 && grep -q "0 failed-to-prove transformations" %t.1 && grep -q "0 Veriton errors" %t.1
// RUN: %veriton-tv --passes=tritongpu-remove-layout-conversions,cse %s > %t.2
// RUN: grep -q "0 incorrect transformations" %t.2 && grep -q "0 failed-to-prove transformations" %t.2 && grep -q "0 Veriton errors" %t.2
#layout0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#layout1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @select_if_combine(%c: i1, %a: tensor<8xi32, #layout0>, %b: tensor<8xi32, #layout0>) -> (tensor<8xi32, #layout0>, tensor<8xi32, #layout0>) {
    %sel = arith.select %c, %a, %b : tensor<8xi32, #layout0>
    %r = scf.if %c -> (tensor<8xi32, #layout0>) {
      %d = arith.subi %sel, %b : tensor<8xi32, #layout0>
      scf.yield %d : tensor<8xi32, #layout0>
    } else {
      %s = arith.addi %sel, %a : tensor<8xi32, #layout0>
      scf.yield %s : tensor<8xi32, #layout0>
    }
    tt.return %sel, %r : tensor<8xi32, #layout0>, tensor<8xi32, #layout0>
  }

  tt.func public @remove_layout_conversions_remat(%k: i32) -> tensor<8xi32, #layout1> {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32, #layout0>
    %sk = tt.splat %k : i32 -> tensor<8xi32, #layout0>
    %p = arith.muli %r, %sk : tensor<8xi32, #layout0>
    %c1 = ttg.convert_layout %p : tensor<8xi32, #layout0> -> tensor<8xi32, #layout1>
    %c2 = ttg.convert_layout %p : tensor<8xi32, #layout0> -> tensor<8xi32, #layout1>
    %s = arith.addi %c1, %c2 : tensor<8xi32, #layout1>
    tt.return %s : tensor<8xi32, #layout1>
  }

  tt.func public @no_remat_volatile(%a: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32, #layout1>
    %sa = tt.splat %a : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>, #layout1>
    %pa = tt.addptr %sa, %r : tensor<8x!tt.ptr<i32>, #layout1>, tensor<8xi32, #layout1>
    %v = tt.load %pa {isVolatile = true} : tensor<8x!tt.ptr<i32>, #layout1>
    %v0 = ttg.convert_layout %v : tensor<8xi32, #layout1> -> tensor<8xi32, #layout0>
    %pa0 = ttg.convert_layout %pa : tensor<8x!tt.ptr<i32>, #layout1> -> tensor<8x!tt.ptr<i32>, #layout0>
    tt.store %pa0, %v0 : tensor<8x!tt.ptr<i32>, #layout0>
    tt.store %pa, %v : tensor<8x!tt.ptr<i32>, #layout1>
    tt.return
  }
}

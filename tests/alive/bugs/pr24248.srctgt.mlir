// Ported from Alive2: alive-tv/bugs/pr24248.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32) -> tensor<2xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %idx0 = arith.constant dense<[0]> : tensor<1xi32>
    %idx1 = arith.constant dense<[1]> : tensor<1xi32>
    %inc = arith.addi %x, %c1 : i32
    %s0 = tt.splat %c0 : i32 -> tensor<1xi32>
    %s1 = tt.splat %inc : i32 -> tensor<1xi32>
    %j0 = tt.join %s0, %s1 : tensor<1xi32> -> tensor<1x2xi32>
    %v0 = tt.reshape %j0 : tensor<1x2xi32> -> tensor<2xi32>
    cf.br ^loop(%v0, %c0 : tensor<2xi32>, i32)
  ^loop(%pos: tensor<2xi32>, %i: i32):
    %pyt = tt.gather %pos[%idx1] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %pxt = tt.gather %pos[%idx0] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %py = tt.unsplat %pyt : tensor<1xi32>
    %inc_py = arith.addi %py, %c1 : i32
    %inc_pyt = tt.splat %inc_py : i32 -> tensor<1xi32>
    %jn = tt.join %pxt, %inc_pyt : tensor<1xi32> -> tensor<1x2xi32>
    %new_pos = tt.reshape %jn : tensor<1x2xi32> -> tensor<2xi32>
    %new_i = arith.addi %i, %c1 : i32
    %cmp = arith.cmpi slt, %new_i, %c1 : i32
    cf.cond_br %cmp, ^loop(%new_pos, %new_i : tensor<2xi32>, i32), ^exit(%pos : tensor<2xi32>)
  ^exit(%ret: tensor<2xi32>):
    tt.return %ret : tensor<2xi32>
  }
  tt.func public @tgt(%x: i32) -> tensor<2xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %idx0 = arith.constant dense<[0]> : tensor<1xi32>
    %idx1 = arith.constant dense<[1]> : tensor<1xi32>
    cf.br ^loop(%c0, %x, %c0 : i32, i32, i32)
  ^loop(%pos_i0: i32, %pos_i1: i32, %i: i32):
    %s0 = tt.splat %pos_i0 : i32 -> tensor<1xi32>
    %s1 = tt.splat %pos_i1 : i32 -> tensor<1xi32>
    %j = tt.join %s0, %s1 : tensor<1xi32> -> tensor<1x2xi32>
    %pos = tt.reshape %j : tensor<1x2xi32> -> tensor<2xi32>
    %pyt = tt.gather %pos[%idx1] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %pxt = tt.gather %pos[%idx0] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %py = tt.unsplat %pyt : tensor<1xi32>
    %px = tt.unsplat %pxt : tensor<1xi32>
    %inc_py = arith.addi %py, %c1 : i32
    %new_i = arith.addi %i, %c1 : i32
    %cmp = arith.cmpi slt, %new_i, %c1 : i32
    cf.cond_br %cmp, ^loop(%px, %inc_py, %new_i : i32, i32, i32), ^exit(%pos : tensor<2xi32>)
  ^exit(%ret: tensor<2xi32>):
    tt.return %ret : tensor<2xi32>
  }
}

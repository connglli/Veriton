// Ported from Alive2: alive-tv/bugs/pr32078.srctgt.ll
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: tensor<2xi32>, %y: tensor<2xi32>) -> i1 {
    %false = arith.constant false
    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %i1 = arith.constant dense<[1]> : tensor<1xi32>
    %x0t = tt.gather %x[%i0] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %y0t = tt.gather %y[%i0] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %x0 = tt.unsplat %x0t : tensor<1xi32>
    %y0 = tt.unsplat %y0t : tensor<1xi32>
    %cmp0 = arith.cmpi eq, %x0, %y0 : i32
    cf.cond_br %cmp0, ^if, ^endif(%false : i1)
  ^if:
    %x1t = tt.gather %x[%i1] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %y1t = tt.gather %y[%i1] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %x1 = tt.unsplat %x1t : tensor<1xi32>
    %y1 = tt.unsplat %y1t : tensor<1xi32>
    %cmp1 = arith.cmpi eq, %x1, %y1 : i32
    cf.br ^endif(%cmp1 : i1)
  ^endif(%and_of_cmps: i1):
    tt.return %and_of_cmps : i1
  }
  tt.func public @tgt(%x: tensor<2xi32>, %y: tensor<2xi32>) -> i1 {
    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %i1 = arith.constant dense<[1]> : tensor<1xi32>
    %vcmp = arith.cmpi eq, %x, %y : tensor<2xi32>
    %c0t = tt.gather %vcmp[%i0] {axis = 0 : i32} : (tensor<2xi1>, tensor<1xi32>) -> tensor<1xi1>
    %c1t = tt.gather %vcmp[%i1] {axis = 0 : i32} : (tensor<2xi1>, tensor<1xi32>) -> tensor<1xi1>
    %cmp0 = tt.unsplat %c0t : tensor<1xi1>
    %cmp1 = tt.unsplat %c1t : tensor<1xi1>
    %and_of_cmps = arith.andi %cmp0, %cmp1 : i1
    tt.return %and_of_cmps : i1
  }
}

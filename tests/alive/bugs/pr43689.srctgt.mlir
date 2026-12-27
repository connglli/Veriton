// Ported from Alive2: alive-tv/bugs/pr43689.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%a: i16, %cmp: i1) -> tensor<2xi16> {
    %p = ub.poison : i16
    %sa = tt.splat %a : i16 -> tensor<1xi16>
    %sp = tt.splat %p : i16 -> tensor<1xi16>
    %j1 = tt.join %sa, %sp : tensor<1xi16> -> tensor<1x2xi16>
    %ins = tt.reshape %j1 : tensor<1x2xi16> -> tensor<2xi16>
    %div = arith.constant dense<[2, 1]> : tensor<2xi16>
    %t1 = arith.remsi %ins, %div : tensor<2xi16>
    %i0 = arith.constant dense<[0]> : tensor<1xi32>
    %e0 = tt.gather %t1[%i0] {axis = 0 : i32} : (tensor<2xi16>, tensor<1xi32>) -> tensor<1xi16>
    %j2 = tt.join %sp, %e0 : tensor<1xi16> -> tensor<1x2xi16>
    %shuf = tt.reshape %j2 : tensor<1x2xi16> -> tensor<2xi16>
    %c7799 = arith.constant dense<[77, 99]> : tensor<2xi16>
    %t2 = arith.select %cmp, %c7799, %shuf : tensor<2xi16>
    tt.return %t2 : tensor<2xi16>
  }
  tt.func public @tgt(%a: i16, %cmp: i1) -> tensor<2xi16> {
    %p = ub.poison : i16
    %c2 = arith.constant 2 : i16
    %sa = tt.splat %a : i16 -> tensor<1xi16>
    %sp = tt.splat %p : i16 -> tensor<1xi16>
    %s2 = tt.splat %c2 : i16 -> tensor<1xi16>
    %j1 = tt.join %sp, %sa : tensor<1xi16> -> tensor<1x2xi16>
    %v1 = tt.reshape %j1 : tensor<1x2xi16> -> tensor<2xi16>
    %jd = tt.join %sp, %s2 : tensor<1xi16> -> tensor<1x2xi16>
    %dv = tt.reshape %jd : tensor<1x2xi16> -> tensor<2xi16>
    %v2 = arith.remsi %v1, %dv : tensor<2xi16>
    %c7799 = arith.constant dense<[77, 99]> : tensor<2xi16>
    %t2 = arith.select %cmp, %c7799, %v2 : tensor<2xi16>
    tt.return %t2 : tensor<2xi16>
  }
}

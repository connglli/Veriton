// Exercise op-parity operations in both veriton-tv and veriton-eval:
// arith.fptosi, math.absf, math.ctlz, tt.clampf, tt.scan, tt.gather, tt.cat.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=#x40200000 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func public @src(%x: f32) -> (i32, tensor<4xi32>) {
    %lo = arith.constant 0.0 : f32
    %hi = arith.constant 10.0 : f32
    %ax = math.absf %x : f32
    %cl = tt.clampf %ax, %lo, %hi, propagateNan = none : f32
    %iv = arith.fptosi %cl : f32 to i32
    %lz = math.ctlz %iv : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sc = "tt.scan"(%r) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %g = tt.gather %sc[%r] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %lz, %g : i32, tensor<4xi32>
  }
  tt.func public @tgt(%x: f32) -> (i32, tensor<4xi32>) {
    %lo = arith.constant 0.0 : f32
    %hi = arith.constant 10.0 : f32
    %ax = math.absf %x : f32
    %cl = tt.clampf %ax, %lo, %hi, propagateNan = none : f32
    %iv = arith.fptosi %cl : f32 to i32
    %lz = math.ctlz %iv : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sc = "tt.scan"(%r) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %g = tt.gather %sc[%r] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %lz, %g : i32, tensor<4xi32>
  }
}

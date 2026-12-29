// Upstream Triton executable test: python/test/unit/language/test_random.py
// Single Philox4x32 bijection round (tt.mulhiui + muli + xori) verified symbolically
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0, 1, 2, 3]" --arg=1="[0, 0, 0, 0]" --arg=2="[0, 0, 0, 0]" --arg=3="[0, 0, 0, 0]" --arg=4=42 --arg=5=7
// CHECK: Status: UB-free
module {
  tt.func public @philox_round(%c0: tensor<4xi32>, %c1: tensor<4xi32>, %c2: tensor<4xi32>, %c3: tensor<4xi32>, %k0: i32, %k1: i32) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) {
    %A = arith.constant dense<-769387645> : tensor<4xi32>
    %B = arith.constant dense<-854695035> : tensor<4xi32>
    %sk0 = tt.splat %k0 : i32 -> tensor<4xi32>
    %sk1 = tt.splat %k1 : i32 -> tensor<4xi32>
    %hi0 = tt.mulhiui %A, %c0 : tensor<4xi32>
    %lo0 = arith.muli %A, %c0 : tensor<4xi32>
    %hi1 = tt.mulhiui %B, %c2 : tensor<4xi32>
    %lo1 = arith.muli %B, %c2 : tensor<4xi32>
    %t0 = arith.xori %hi1, %c1 : tensor<4xi32>
    %n0 = arith.xori %t0, %sk0 : tensor<4xi32>
    %t2 = arith.xori %hi0, %c3 : tensor<4xi32>
    %n2 = arith.xori %t2, %sk1 : tensor<4xi32>
    tt.return %n0, %lo1, %n2, %lo0 : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>
  }
}

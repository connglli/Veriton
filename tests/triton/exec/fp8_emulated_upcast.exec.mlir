// Upstream Triton executable test: python/test/unit/language/test_conversions.py
// (upcast_emulated vs type_convert_triton for float8e5 -> float32).
// Verifies Triton's bit-level emulated FP8 E5M2 upcast matches tt.fp_to_fp bit-for-bit
// on normal and subnormal values across veriton-exec + automatic veriton-eval cross-check.
// TEST-ARGS: --arg=0="[0x00, 0x01, 0x3c, 0xbc]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(_ +zero 8 24), (fp #b0 #x6f #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (fp #b1 #x7f #b00000000000000000000000)]
// CHECK: ret_1 = [(_ +zero 8 24), (fp #b0 #x6f #b00000000000000000000000), (fp #b0 #x7f #b00000000000000000000000), (fp #b1 #x7f #b00000000000000000000000)]
module {
  tt.func public @fp8e5_upcast_emulated(%x: tensor<4xf8E5M2>) -> (tensor<4xf32>, tensor<4xf32>) {
    %hw = tt.fp_to_fp %x : tensor<4xf8E5M2> -> tensor<4xf32>
    %xi8 = tt.bitcast %x : tensor<4xf8E5M2> -> tensor<4xi8>
    %xu = arith.extui %xi8 : tensor<4xi8> to tensor<4xi32>
    %c3 = arith.constant dense<3> : tensor<4xi32>
    %c31 = arith.constant dense<31> : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %c7 = arith.constant dense<7> : tensor<4xi32>
    %c21 = arith.constant dense<21> : tensor<4xi32>
    %c23 = arith.constant dense<23> : tensor<4xi32>
    %c31s = arith.constant dense<31> : tensor<4xi32>
    %comp = arith.constant dense<5.1922968585348276E+33> : tensor<4xf32>
    %mant = arith.andi %xu, %c3 : tensor<4xi32>
    %sh_e = arith.shrui %xu, %c2 : tensor<4xi32>
    %exp = arith.andi %sh_e, %c31 : tensor<4xi32>
    %sgn = arith.shrui %xu, %c7 : tensor<4xi32>
    %s31 = arith.shli %sgn, %c31s : tensor<4xi32>
    %e23 = arith.shli %exp, %c23 : tensor<4xi32>
    %m21 = arith.shli %mant, %c21 : tensor<4xi32>
    %o1 = arith.ori %s31, %e23 : tensor<4xi32>
    %o2 = arith.ori %o1, %m21 : tensor<4xi32>
    %f0 = tt.bitcast %o2 : tensor<4xi32> -> tensor<4xf32>
    %emu = arith.mulf %f0, %comp : tensor<4xf32>
    tt.return %hw, %emu : tensor<4xf32>, tensor<4xf32>
  }
}

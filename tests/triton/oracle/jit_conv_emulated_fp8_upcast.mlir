// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_conversions.py (upcast_emulated FP8 E4M3 -> f32)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i8:0x38,0x3c,0xb8,0x7e --arg=1=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_emulated_fp8_upcast(%in_ptr: !tt.ptr<i8>, %out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %y = arith.constant dense<1.329228E+36> : tensor<4xf32>
    %y_0 = arith.constant dense<20> : tensor<4xi32>
    %y_1 = arith.constant dense<23> : tensor<4xi32>
    %y_2 = arith.constant dense<31> : tensor<4xi32>
    %exponent = arith.constant dense<15> : tensor<4xi32>
    %exponent_3 = arith.constant dense<3> : tensor<4xi32>
    %cst = arith.constant dense<7> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %x_4 = tt.addptr %x, %offs : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %x_5 = tt.load %x_4 : tensor<4x!tt.ptr<i8>>
    %x_6 = arith.extui %x_5 : tensor<4xi8> to tensor<4xi32>
    %mantissa = arith.andi %x_6, %cst : tensor<4xi32>
    %exponent_7 = arith.shrui %x_6, %exponent_3 : tensor<4xi32>
    %exponent_8 = arith.andi %exponent_7, %exponent : tensor<4xi32>
    %sign = arith.shrui %x_6, %cst : tensor<4xi32>
    %y_9 = arith.shli %sign, %y_2 : tensor<4xi32>
    %y_10 = arith.shli %exponent_8, %y_1 : tensor<4xi32>
    %y_11 = arith.ori %y_9, %y_10 : tensor<4xi32>
    %y_12 = arith.shli %mantissa, %y_0 : tensor<4xi32>
    %y_13 = arith.ori %y_11, %y_12 : tensor<4xi32>
    %y_14 = tt.bitcast %y_13 : tensor<4xi32> -> tensor<4xf32>
    %y_15 = arith.mulf %y_14, %y : tensor<4xf32>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %1, %y_15 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

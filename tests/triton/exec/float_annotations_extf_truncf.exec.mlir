// Upstream Triton executable test: python/test/unit/language/test_annotations.py (test_float_annotation)
// Verifies f16/bf16 -> f32 extf and f64 -> f32 truncf on 0.0, 42.0, inf, nan
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[0.0, 42.0, inf, nan]" --arg=1="[0.0, 42.0, inf, nan]" --arg=2="[0.0, 42.0, inf, nan]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(_ +zero 8 24), (fp #b0 #x84 #b01010000000000000000000), (_ +oo 8 24), (_ NaN 8 24)]
// CHECK: ret_1 = [(_ +zero 8 24), (fp #b0 #x84 #b01010000000000000000000), (_ +oo 8 24), (_ NaN 8 24)]
// CHECK: ret_2 = [(_ +zero 8 24), (fp #b0 #x84 #b01010000000000000000000), (_ +oo 8 24), (_ NaN 8 24)]
module {
  tt.func public @float_ann(%a: tensor<4xf16>, %b: tensor<4xbf16>, %c: tensor<4xf64>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %r0 = arith.extf %a : tensor<4xf16> to tensor<4xf32>
    %r1 = arith.extf %b : tensor<4xbf16> to tensor<4xf32>
    %r2 = arith.truncf %c : tensor<4xf64> to tensor<4xf32>
    tt.return %r0, %r1, %r2 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }
}

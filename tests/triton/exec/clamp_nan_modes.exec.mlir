// Upstream Triton executable test: python/test/unit/language/test_core.py (test_clamp)
// Verifies tt.clampf with propagateNan = none vs all on finite, out-of-range, and NaN inputs
// across veriton-exec and automatic veriton-eval witness cross-check.
// TEST-ARGS: --arg=0="[-5.0, 2.0, 10.0, 0x7fc00000]" --arg=1="[0.0, 0.0, 0.0, 0.0]" --arg=2="[4.0, 4.0, 4.0, 4.0]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(_ +zero 8 24), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (_ +zero 8 24)]
// CHECK: ret_1 = [(_ +zero 8 24), (fp #b0 #x80 #b00000000000000000000000), (fp #b0 #x81 #b00000000000000000000000), (_ NaN 8 24)]
module {
  tt.func public @clamp_nan_modes(%x: tensor<4xf32>, %lo: tensor<4xf32>, %hi: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %none = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<4xf32>
    %all = tt.clampf %x, %lo, %hi, propagateNan = all : tensor<4xf32>
    tt.return %none, %all : tensor<4xf32>, tensor<4xf32>
  }
}

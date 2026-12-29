// Upstream Triton executable test: python/test/unit/language/test_tensor_descriptor.py
// Verifies tt.make_tensor_descriptor + descriptor_load/store with PAD_ZERO and PAD_NAN on OOB lanes
// via veriton-eval (--mem/--dump-mem) and veriton-exec.
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=0000803f00000040 %s | grep -qF "ret_0 = [1 (0x3f800000), 2 (0x40000000), 0 (0x0), 0 (0x0)]"
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=0000803f00000040 %s | grep -qF "ret_1 = [1 (0x3f800000), 2 (0x40000000), NaN (0x7fc00000), NaN (0x7fc00000)]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @descriptor_pad_modes(%base: !tt.ptr<f32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i64
    %d_zero = tt.make_tensor_descriptor %base, [%c2], [%c1] : <f32>, <4xf32>
    %d_nan = tt.make_tensor_descriptor %base, [%c2], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    %v0 = tt.descriptor_load %d_zero[%c0] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    %v1 = tt.descriptor_load %d_nan[%c0] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %v0, %v1 : tensor<4xf32>, tensor<4xf32>
  }
}

// Verify veriton-eval and veriton-tv --concrete-precheck on tensor descriptors
// (make_tensor_descriptor, descriptor_load, descriptor_store, descriptor_gather,
// descriptor_scatter, and !tt.tensordesc arguments).
// RUN: %veriton-eval --eval --arg=0=0x10000 --arg=1=3 --arg=2=1 %s | grep -q "1.5 (0x3fc00000), 2.5 (0x40200000), NaN (0x7fc00000), NaN (0x7fc00000)"
// RUN: %veriton-eval --passes=triton-rewrite-tensor-descriptor-to-pointer --arg=0=0x10000 --arg=1=3 --arg=2=1 %s
// RUN: not %veriton-tv --concrete-precheck %S/../tv/memory/descriptor_pad_mismatch_bug.srctgt.mlir | grep -q "Value mismatch"
module {
  tt.func @desc_roundtrip(%base: !tt.ptr<f32>, %n: i32, %idx: i32) -> tensor<4xf32> {
    %c1 = arith.constant 1 : i64
    %v = arith.constant dense<[1.5, 2.5, 3.5, 4.5]> : tensor<4xf32>
    %d = tt.make_tensor_descriptor %base, [%n], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    tt.descriptor_store %d[%idx], %v : !tt.tensordesc<4xf32>, tensor<4xf32>
    %r = tt.descriptor_load %d[%idx] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}

// Verify rank-reduced tt.descriptor_load and tt.descriptor_store (dropping
// leading unit dimensions, as produced by triton-combine) verify cleanly in
// both SMT and concrete evaluation.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=0x10000 --arg=1=4 --arg=2=4 --arg=3=4 --arg=4=1 --arg=5=0 --arg=6=0 --arg=7="[1.0,2.0,3.0,4.0]" %s | grep -q "DISAGREE_EQUAL"
// RUN: %veriton-tv --passes=triton-combine --func=combine_load %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --passes=triton-combine --func=combine_load --arg=0=0x10000 --arg=1=4 --arg=2=4 --arg=3=4 --arg=4=1 --arg=5=0 --arg=6=0 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func public @src(%base: !tt.ptr<f32>, %sh0: i32, %sh1: i32, %st0: i64, %st1: i64, %i0: i32, %i1: i32, %v: tensor<4xf32>) {
    %desc = tt.make_tensor_descriptor %base, [%sh0, %sh1], [%st0, %st1] : !tt.ptr<f32>, !tt.tensordesc<1x4xf32>
    %v2 = tt.reshape %v : tensor<4xf32> -> tensor<1x4xf32>
    tt.descriptor_store %desc[%i0, %i1], %v2 : !tt.tensordesc<1x4xf32>, tensor<1x4xf32>
    tt.return
  }

  tt.func public @tgt(%base: !tt.ptr<f32>, %sh0: i32, %sh1: i32, %st0: i64, %st1: i64, %i0: i32, %i1: i32, %v: tensor<4xf32>) {
    %desc = tt.make_tensor_descriptor %base, [%sh0, %sh1], [%st0, %st1] : !tt.ptr<f32>, !tt.tensordesc<1x4xf32>
    tt.descriptor_store %desc[%i0, %i1], %v : !tt.tensordesc<1x4xf32>, tensor<4xf32>
    tt.return
  }

  tt.func public @combine_load(%base: !tt.ptr<f32>, %sh0: i32, %sh1: i32, %st0: i64, %st1: i64, %i0: i32, %i1: i32) -> tensor<4xf32> {
    %desc = tt.make_tensor_descriptor %base, [%sh0, %sh1], [%st0, %st1] : !tt.ptr<f32>, !tt.tensordesc<1x4xf32>
    %v = tt.descriptor_load %desc[%i0, %i1] : !tt.tensordesc<1x4xf32> -> tensor<1x4xf32>
    %r = tt.reshape %v : tensor<1x4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}

// Verify Veriton's tensor descriptor semantics match Triton's own
// triton-rewrite-tensor-descriptor-to-pointer pass across load (PAD_ZERO and
// PAD_NAN), store, gather, and scatter.
// RUN: %veriton-tv --passes=triton-rewrite-tensor-descriptor-to-pointer %s | grep -q "5 correct transformations"
module {
  tt.func @desc_load_zero(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                          %n: i32, %idx: i32) -> tensor<4xf32> {
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%n], [%c1] : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%idx] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @desc_load_nan(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %n: i32, %idx: i32) -> tensor<4xf32> {
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%n], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%idx] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @desc_store_2d(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                         %m: i32, %n: i32, %r: i32, %c: i32,
                         %v: tensor<2x2xi32>) {
    %c2 = arith.constant 2 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%m, %n], [%c2, %c1] : <i32>, <2x2xi32>
    tt.descriptor_store %d[%r, %c], %v : !tt.tensordesc<2x2xi32>, tensor<2x2xi32>
    tt.return
  }

  tt.func @desc_gather(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                       %m: i32, %n: i32,
                       %xoff: tensor<8xi32>, %yoff: i32) -> tensor<8x8xf32> {
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%m, %n], [%c8, %c1] : <f32>, <1x8xf32>
    %r = tt.descriptor_gather %d[%xoff, %yoff] : (!tt.tensordesc<1x8xf32>, tensor<8xi32>, i32) -> tensor<8x8xf32>
    tt.return %r : tensor<8x8xf32>
  }

  tt.func @desc_scatter(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                        %m: i32, %n: i32,
                        %xoff: tensor<8xi32>, %yoff: i32,
                        %v: tensor<8x8xf32>) {
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%m, %n], [%c8, %c1] : <f32>, <1x8xf32>
    tt.descriptor_scatter %d[%xoff, %yoff], %v : !tt.tensordesc<1x8xf32>, tensor<8xi32>, i32, tensor<8x8xf32>
    tt.return
  }
}

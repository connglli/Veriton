// Cross-check veriton-exec (Z3) and veriton-eval (zero-Z3) on OOB tensor
// descriptor loads (PAD_ZERO and PAD_NAN).
// TEST-ARGS: --arg 0=0x10000 --arg 1=0 --arg 2=0
// CHECK: Status: UB-free (defined executions exist)
// CHECK: Return poison: unreachable
module {
  tt.func @oob_pad_nan(%base: !tt.ptr<f32>, %n: i32, %idx: i32) -> tensor<4xf32> {
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%n], [%c1] {padding = 2 : i32} : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%idx] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @oob_pad_zero(%base: !tt.ptr<f32>, %n: i32, %idx: i32) -> tensor<4xf32> {
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%n], [%c1] : <f32>, <4xf32>
    %r = tt.descriptor_load %d[%idx] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }
}

// Verify i16 x_offsets in tt.descriptor_gather sign-extend properly in both
// SMT and Eval/ConcretePrecheck (negative i16 offsets are OOB -> pad zero).
// RUN: %veriton-tv --concrete-precheck --passes=triton-rewrite-tensor-descriptor-to-pointer %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --eval --arg=0=0x10000 --arg=1=-1 %s | grep -q "0x0, 0x0, 0x0, 0x0"
module {
  tt.func @gather_i16(%base: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                      %rows: tensor<8xi16>) -> tensor<8x8xi32> {
    %c16 = arith.constant 16 : i32
    %c0 = arith.constant 0 : i32
    %c8_64 = arith.constant 8 : i64
    %c1_64 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%c16, %c16], [%c8_64, %c1_64] : <i32>, <1x8xi32>
    %r = tt.descriptor_gather %d[%rows, %c0] : (!tt.tensordesc<1x8xi32>, tensor<8xi16>, i32) -> tensor<8x8xi32>
    tt.return %r : tensor<8x8xi32>
  }
}

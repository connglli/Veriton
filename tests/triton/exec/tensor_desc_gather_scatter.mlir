// Upstream Triton executable test: python/test/unit/language/test_tensor_descriptor.py
// Verifies tt.descriptor_gather (1-row block, OOB zero-padding) and tt.descriptor_scatter via veriton-eval & veriton-exec.
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=01000000020000000300000004000000 %s | grep -q "ret_0 = \[0x3, 0x4, 0x0, 0x0"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=01000000020000000300000004000000 %s | grep -q "mem\[0x20000\] = 0x03"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=01000000020000000300000004000000 %s | grep -q "mem\[0x20004\] = 0x04"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @desc_gather_scatter(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) -> tensor<8x8xi32> {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c2_64 = arith.constant 2 : i64
    %c1_64 = arith.constant 1 : i64
    %rows_g = arith.constant dense<[1, 5, 5, 5, 5, 5, 5, 5]> : tensor<8xi32>
    %rows_s = arith.constant dense<[0, 5, 5, 5, 5, 5, 5, 5]> : tensor<8xi32>
    %ds = tt.make_tensor_descriptor %src, [%c2, %c2], [%c2_64, %c1_64] : <i32>, <1x8xi32>
    %dd = tt.make_tensor_descriptor %dst, [%c2, %c2], [%c2_64, %c1_64] : <i32>, <1x8xi32>
    %v = tt.descriptor_gather %ds[%rows_g, %c0] : (!tt.tensordesc<1x8xi32>, tensor<8xi32>, i32) -> tensor<8x8xi32>
    tt.descriptor_scatter %dd[%rows_s, %c0], %v : !tt.tensordesc<1x8xi32>, tensor<8xi32>, i32, tensor<8x8xi32>
    tt.return %v : tensor<8x8xi32>
  }
}

// Ported from Alive2: alive-tv/sadd_overflow_vec.srctgt.ll
module {
  tt.func public @src() -> tensor<2xi1> {
    %a = arith.constant dense<[2147483647, 2147483647]> : tensor<2xi32>
    %b = arith.constant dense<[1, 1]> : tensor<2xi32>
    %a64 = arith.extsi %a : tensor<2xi32> to tensor<2xi64>
    %b64 = arith.extsi %b : tensor<2xi32> to tensor<2xi64>
    %s64 = arith.addi %a64, %b64 : tensor<2xi64>
    %s32 = arith.trunci %s64 : tensor<2xi64> to tensor<2xi32>
    %se = arith.extsi %s32 : tensor<2xi32> to tensor<2xi64>
    %ov = arith.cmpi ne, %se, %s64 : tensor<2xi64>
    tt.return %ov : tensor<2xi1>
  }
  tt.func public @tgt() -> tensor<2xi1> {
    %t = arith.constant dense<[true, true]> : tensor<2xi1>
    tt.return %t : tensor<2xi1>
  }
}

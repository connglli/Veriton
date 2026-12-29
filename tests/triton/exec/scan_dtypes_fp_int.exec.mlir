// Upstream Triton executable test: python/test/unit/language/test_core.py (test_scan_dtype)
// Verifies associative scan across i8, f16, and bf16 tensors on veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[10, 20, 30, 40]" --arg=1="[1.0, 2.0, 3.0, 4.0]" --arg=2="[1.0, 0.5, 0.25, 0.25]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x0a, #x1e, #x3c, #x64]
// CHECK: ret_1 = [(fp #b0 #b01111 #b0000000000), (fp #b0 #b10000 #b1000000000), (fp #b0 #b10001 #b1000000000), (fp #b0 #b10010 #b0100000000)]
// CHECK: ret_2 = [(fp #b0 #x7f #b0000000), (fp #b0 #x7f #b1000000), (fp #b0 #x7f #b1100000), (fp #b0 #x80 #b0000000)]
module {
  tt.func public @scan_dtypes(%a: tensor<4xi8>, %b: tensor<4xf16>, %c: tensor<4xbf16>) -> (tensor<4xi8>, tensor<4xf16>, tensor<4xbf16>) {
    %s8 = "tt.scan"(%a) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%x: i8, %y: i8):
      %r = arith.addi %x, %y : i8
      tt.scan.return %r : i8
    }) : (tensor<4xi8>) -> tensor<4xi8>
    %sf16 = "tt.scan"(%b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%x: f16, %y: f16):
      %r = arith.addf %x, %y : f16
      tt.scan.return %r : f16
    }) : (tensor<4xf16>) -> tensor<4xf16>
    %sbf16 = "tt.scan"(%c) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%x: bf16, %y: bf16):
      %r = arith.addf %x, %y : bf16
      tt.scan.return %r : bf16
    }) : (tensor<4xbf16>) -> tensor<4xbf16>
    tt.return %s8, %sf16, %sbf16 : tensor<4xi8>, tensor<4xf16>, tensor<4xbf16>
  }
}

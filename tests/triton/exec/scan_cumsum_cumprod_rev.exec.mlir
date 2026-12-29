// Upstream Triton executable test: python/test/unit/language/test_core.py (test_scan_1d)
// Verifies forward cumsum, reverse cumsum, cumprod, and 2D axis-1 scan across veriton-exec + veriton-eval.
// TEST-ARGS: --arg=0="[1, 2, 3, 4]" --arg=1="[1, 2, 3, 4, 5, 6, 7, 8]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [#x00000001, #x00000003, #x00000006, #x0000000a]
// CHECK: ret_1 = [#x0000000a, #x00000009, #x00000007, #x00000004]
// CHECK: ret_2 = [#x00000001, #x00000002, #x00000006, #x00000018]
// CHECK: ret_3 = [#x00000001, #x00000003, #x00000006, #x0000000a, #x00000005, #x0000000b, #x00000012, #x0000001a]
module {
  tt.func public @scans(%x: tensor<4xi32>, %m: tensor<2x4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<2x4xi32>) {
    %cs = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %csr = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %cp = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %p = arith.muli %a, %b : i32
      tt.scan.return %p : i32
    }) : (tensor<4xi32>) -> tensor<4xi32>
    %s2d = "tt.scan"(%m) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<2x4xi32>) -> tensor<2x4xi32>
    tt.return %cs, %csr, %cp, %s2d : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<2x4xi32>
  }
}

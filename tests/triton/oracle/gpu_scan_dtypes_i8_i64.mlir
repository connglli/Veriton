// Upstream Triton executable test: python/test/unit/language/test_core.py (test_scan_dtype)
// Live GPU vs veriton-eval bit-exact cross-check on i8 wrapping vs i64 exact cumprod & reverse cumsum.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i8:8,8,8,8 --arg=1=buf:i8:4 --arg=2=buf:i64:4 --arg=3=buf:i64:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_scan_dt(%X: !tt.ptr<i8>, %O8: !tt.ptr<i8>, %O64: !tt.ptr<i64>, %OR: !tt.ptr<i64>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i8>>
    %r8 = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i8, %b: i8):
      %p = arith.muli %a, %b : i8
      tt.scan.return %p : i8
    }) : (tensor<4xi8>) -> tensor<4xi8>
    %w = arith.extsi %x : tensor<4xi8> to tensor<4xi64>
    %r64 = "tt.scan"(%w) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i64, %b: i64):
      %p = arith.muli %a, %b : i64
      tt.scan.return %p : i64
    }) : (tensor<4xi64>) -> tensor<4xi64>
    %rev = "tt.scan"(%w) <{axis = 0 : i32, reverse = true}> ({
    ^bb0(%a: i64, %b: i64):
      %s = arith.addi %a, %b : i64
      tt.scan.return %s : i64
    }) : (tensor<4xi64>) -> tensor<4xi64>
    %o0b = tt.splat %O8 : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %o0p = tt.addptr %o0b, %off : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    tt.store %o0p, %r8 : tensor<4x!tt.ptr<i8>>
    %o1b = tt.splat %O64 : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %o1p = tt.addptr %o1b, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    tt.store %o1p, %r64 : tensor<4x!tt.ptr<i64>>
    %o2b = tt.splat %OR : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %o2p = tt.addptr %o2b, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    tt.store %o2p, %rev : tensor<4x!tt.ptr<i64>>
    tt.return
  }
}

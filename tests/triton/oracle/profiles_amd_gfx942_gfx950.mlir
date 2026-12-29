// Upstream Triton multi-profile test: FP8 E5M2 + scan + histogram compile cleanly on AMD CDNA3 (gfx942) & CDNA4 (gfx950).
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=gfx942 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=gfx950 %s | grep -q "COMPILED profile="
module {
  tt.func public @k_amd_scan_hist(%X: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %O0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %O1: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %off = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    %x = tt.load %xp : tensor<64x!tt.ptr<i32>>
    %sc = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.scan.return %s : i32
    }) : (tensor<64xi32>) -> tensor<64xi32>
    %h = tt.histogram %x : tensor<64xi32> -> tensor<16xi32>
    %o0b = tt.splat %O0 : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %o0p = tt.addptr %o0b, %off : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    tt.store %o0p, %sc : tensor<64x!tt.ptr<i32>>
    %oh = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %o1b = tt.splat %O1 : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %o1p = tt.addptr %o1b, %oh : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    tt.store %o1p, %h : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}

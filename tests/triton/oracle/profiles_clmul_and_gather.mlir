// Upstream Triton multi-profile test: tt.clmul + tt.gather compile cleanly across SM80, SM90, SM100, and GFX942.
// REQUIRES: triton-python
// RUN: %triton-exec --compile-only --profile=sm80 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=sm100 %s | grep -q "COMPILED profile="
// RUN: %triton-exec --compile-only --profile=gfx942 %s | grep -q "COMPILED profile="
module {
  tt.func public @k_clmul_gather(%A: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %I: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %O: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %off = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %ab = tt.splat %A : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ap = tt.addptr %ab, %off : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %a = tt.load %ap : tensor<16x!tt.ptr<i32>>
    %ib = tt.splat %I : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %idx = tt.load %ip : tensor<16x!tt.ptr<i32>>
    %g = tt.gather %a[%idx] {axis = 0 : i32} : (tensor<16xi32>, tensor<16xi32>) -> tensor<16xi32>
    %r = tt.clmul %a, %g : tensor<16xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    tt.store %op, %r : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}

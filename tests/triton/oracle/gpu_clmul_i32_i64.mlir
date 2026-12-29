// Upstream Triton executable test: python/test/unit/language/test_core.py (test_clmul_edge_cases)
// Live GPU vs veriton-eval bit-exact cross-check on i32 and i64 carry-less multiplication.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,3,0xffffffff --arg=1=buf:i32:3,0x80000000,0x55555555,0x80000001 --arg=2=buf:i64:0,1,0x123456789abcdef0,-1 --arg=3=buf:i64:7,0x8000000000000000,0x0fedcba987654321,3 --arg=4=buf:i32:4 --arg=5=buf:i64:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_clmul_32_64(%A32: !tt.ptr<i32>, %B32: !tt.ptr<i32>, %A64: !tt.ptr<i64>, %B64: !tt.ptr<i64>, %O32: !tt.ptr<i32>, %O64: !tt.ptr<i64>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %b0 = tt.splat %A32 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b1 = tt.splat %B32 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b2 = tt.splat %A64 : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %b3 = tt.splat %B64 : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %p3 = tt.addptr %b3, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %a32 = tt.load %p0 : tensor<4x!tt.ptr<i32>>
    %b32 = tt.load %p1 : tensor<4x!tt.ptr<i32>>
    %a64 = tt.load %p2 : tensor<4x!tt.ptr<i64>>
    %b64 = tt.load %p3 : tensor<4x!tt.ptr<i64>>
    %r32 = tt.clmul %a32, %b32 : tensor<4xi32>
    %r64 = tt.clmul %a64, %b64 : tensor<4xi64>
    %ob0 = tt.splat %O32 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %o0 = tt.addptr %ob0, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %ob1 = tt.splat %O64 : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %o1 = tt.addptr %ob1, %off : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    tt.store %o0, %r32 : tensor<4x!tt.ptr<i32>>
    tt.store %o1, %r64 : tensor<4x!tt.ptr<i64>>
    tt.return
  }
}

// Upstream Triton executable tests: python/test/unit/language/test_random.py & test_core.py
// Live GPU vs veriton-eval bit-exact cross-check on Philox mulhiui/muli/xori and bit shifts/masks.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0x80000000,15,0x12345678,-1 --arg=1=buf:i32:1,4,8,16 --arg=2=buf:i32:4 --arg=3=buf:i32:4 --arg=4=buf:i32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_bitops_philox(%X: !tt.ptr<i32>, %S: !tt.ptr<i32>, %O0: !tt.ptr<i32>, %O1: !tt.ptr<i32>, %O2: !tt.ptr<i32>) {
    %A = arith.constant dense<-769387645> : tensor<4xi32>
    %K = arith.constant dense<-1640531527> : tensor<4xi32>
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<i32>>
    %sb = tt.splat %S : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %s = tt.load %sp : tensor<4x!tt.ptr<i32>>
    %ashr = arith.shrsi %x, %s : tensor<4xi32>
    %lshr = arith.shrui %x, %s : tensor<4xi32>
    %r0 = arith.xori %ashr, %lshr : tensor<4xi32>
    %hi = tt.mulhiui %A, %x : tensor<4xi32>
    %lo = arith.muli %A, %x : tensor<4xi32>
    %r1 = arith.xori %hi, %lo : tensor<4xi32>
    %shl = arith.shli %x, %s : tensor<4xi32>
    %m0 = arith.andi %shl, %K : tensor<4xi32>
    %r2 = arith.ori %m0, %lshr : tensor<4xi32>
    %b0 = tt.splat %O0 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p0, %r0 : tensor<4x!tt.ptr<i32>>
    %b1 = tt.splat %O1 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p1, %r1 : tensor<4x!tt.ptr<i32>>
    %b2 = tt.splat %O2 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %p2, %r2 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

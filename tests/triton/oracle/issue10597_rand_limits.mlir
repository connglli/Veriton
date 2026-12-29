// Upstream Triton regression: python/test/unit/language/test_random.py (issue #10597)
// 3-way check on [INT32_MIN, INT32_MAX]: GPU vs veriton-eval, GPU --diff vs buggy absi, and veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:-2147483648,2147483647 --arg=1=buf:f32:2 %s | grep -q "ORACLE_MATCH"
// RUN: not %triton-exec --diff %s %S/issue10597_rand_limits.tgt.mlir --arg=0=buf:i32:-2147483648,2147483647 --arg=1=buf:f32:2 | grep -q "GPU_DIFF"
// RUN: not %veriton-tv %s %S/issue10597_rand_limits.tgt.mlir | grep -q "Mismatch in global memory"
module {
  tt.func public @k_rand_limits(%inp: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %zero = arith.constant dense<0> : tensor<2xi32>
    %neg1 = arith.constant dense<-1> : tensor<2xi32>
    %scale = arith.constant dense<4.6566126E-10> : tensor<2xf32>
    %idx = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %ibp = tt.splat %inp : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %iptrs = tt.addptr %ibp, %idx : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %x = tt.load %iptrs : tensor<2x!tt.ptr<i32>>
    %lt = arith.cmpi slt, %x, %zero : tensor<2xi32>
    %inv = arith.xori %x, %neg1 : tensor<2xi32>
    %folded = arith.select %lt, %inv, %x : tensor<2xi1>, tensor<2xi32>
    %f = arith.sitofp %folded : tensor<2xi32> to tensor<2xf32>
    %y = arith.mulf %f, %scale : tensor<2xf32>
    %obp = tt.splat %out : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %optrs = tt.addptr %obp, %idx : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    tt.store %optrs, %y : tensor<2x!tt.ptr<f32>>
    tt.return
  }
}

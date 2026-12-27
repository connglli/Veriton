// Ported from Alive2: alive-tv/memory/aggregate-vector.src.ll
module {
  tt.func public @src(%g: !tt.ptr<i64>) -> tensor<2xi64> {
    %v0 = arith.constant 123 : i64
    %v1 = arith.constant 112312312 : i64
    %c1 = arith.constant 1 : i64
    tt.store %g, %v0 : !tt.ptr<i64>
    %g1 = tt.addptr %g, %c1 : !tt.ptr<i64>, i64
    tt.store %g1, %v1 : !tt.ptr<i64>
    %rng = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %sp = tt.splat %g : !tt.ptr<i64> -> tensor<2x!tt.ptr<i64>>
    %ptrs = tt.addptr %sp, %rng : tensor<2x!tt.ptr<i64>>, tensor<2xi32>
    %r = tt.load %ptrs : tensor<2x!tt.ptr<i64>>
    tt.return %r : tensor<2xi64>
  }
  tt.func public @tgt(%g: !tt.ptr<i64>) -> tensor<2xi64> {
    %v0 = arith.constant 123 : i64
    %v1 = arith.constant 112312312 : i64
    %c1 = arith.constant 1 : i64
    tt.store %g, %v0 : !tt.ptr<i64>
    %g1 = tt.addptr %g, %c1 : !tt.ptr<i64>, i64
    tt.store %g1, %v1 : !tt.ptr<i64>
    %r = arith.constant dense<[123, 112312312]> : tensor<2xi64>
    tt.return %r : tensor<2xi64>
  }
}

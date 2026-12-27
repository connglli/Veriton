// Ported from Alive2: alive-tv/constexpr/zeroinitializer.src.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i32>) {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %sp, %rng : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %z = arith.constant dense<0> : tensor<4xi32>
    tt.store %ptrs, %z : tensor<4x!tt.ptr<i32>>
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i32>) {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %sp, %rng : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %z = arith.constant dense<[0, 0, 0, 0]> : tensor<4xi32>
    tt.store %ptrs, %z : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}

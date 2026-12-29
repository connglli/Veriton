// Buggy pre-#10597 target: math.absi overflows on INT32_MIN, producing -1.0.
module {
  tt.func public @k_rand_limits(%inp: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %scale = arith.constant dense<4.6566126E-10> : tensor<2xf32>
    %idx = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %ibp = tt.splat %inp : !tt.ptr<i32> -> tensor<2x!tt.ptr<i32>>
    %iptrs = tt.addptr %ibp, %idx : tensor<2x!tt.ptr<i32>>, tensor<2xi32>
    %x = tt.load %iptrs : tensor<2x!tt.ptr<i32>>
    %folded = math.absi %x : tensor<2xi32>
    %f = arith.sitofp %folded : tensor<2xi32> to tensor<2xf32>
    %y = arith.mulf %f, %scale : tensor<2xf32>
    %obp = tt.splat %out : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %optrs = tt.addptr %obp, %idx : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    tt.store %optrs, %y : tensor<2x!tt.ptr<f32>>
    tt.return
  }
}

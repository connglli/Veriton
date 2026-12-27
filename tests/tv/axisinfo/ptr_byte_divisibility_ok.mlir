// Regression test: AxisInfo stores pointer divisibility in BYTES (not elements).
// CHECK-AXIS-INFO
// EXPECT-EVAL: AXISINFO_CONCRETE_OK
module {
  tt.func public @test(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4x!tt.ptr<f32>> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p = tt.addptr %sp, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %p : tensor<4x!tt.ptr<f32>>
  }
}

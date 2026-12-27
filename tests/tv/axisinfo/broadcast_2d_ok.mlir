// Sound AxisInfo: 2D broadcast of make_range has sound contiguity/constancy.
// CHECK-AXIS-INFO
// EXPECT-EVAL: AXISINFO_CONCRETE_OK
module {
  tt.func public @test() -> tensor<2x4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %e = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %b = tt.broadcast %e : tensor<1x4xi32> -> tensor<2x4xi32>
    tt.return %b : tensor<2x4xi32>
  }
}

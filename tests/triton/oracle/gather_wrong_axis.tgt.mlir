// Buggy target: gathers along axis 1 instead of axis 0.
module {
  tt.func public @k_gather(%S: !tt.ptr<i32>, %I: !tt.ptr<i32>, %O: !tt.ptr<i32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %off = tt.reshape %r : tensor<4xi32> -> tensor<2x2xi32>
    %sb = tt.splat %S : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %sp = tt.addptr %sb, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %src = tt.load %sp : tensor<2x2x!tt.ptr<i32>>
    %ib = tt.splat %I : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %ip = tt.addptr %ib, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    %idx = tt.load %ip : tensor<2x2x!tt.ptr<i32>>
    %g = tt.gather %src[%idx] {axis = 1 : i32} : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
    %ob = tt.splat %O : !tt.ptr<i32> -> tensor<2x2x!tt.ptr<i32>>
    %op = tt.addptr %ob, %off : tensor<2x2x!tt.ptr<i32>>, tensor<2x2xi32>
    tt.store %op, %g : tensor<2x2x!tt.ptr<i32>>
    tt.return
  }
}

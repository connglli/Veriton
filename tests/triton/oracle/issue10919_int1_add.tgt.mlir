// Buggy pre-#10919 target: saturating ori instead of mod-2 addi on i1.
module {
  tt.func public @k_int1_add(%X: !tt.ptr<i1>, %Y: !tt.ptr<i1>, %Z: !tt.ptr<i1>) {
    %cst = arith.constant dense<0> : tensor<4xi8>
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %X_s = tt.splat %X : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %xp = tt.addptr %X_s, %off : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %xb = tt.bitcast %xp : tensor<4x!tt.ptr<i1>> -> tensor<4x!tt.ptr<i8>>
    %xv = tt.load %xb : tensor<4x!tt.ptr<i8>>
    %x1 = arith.cmpi ne, %xv, %cst : tensor<4xi8>
    %Y_s = tt.splat %Y : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %yp = tt.addptr %Y_s, %off : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %yb = tt.bitcast %yp : tensor<4x!tt.ptr<i1>> -> tensor<4x!tt.ptr<i8>>
    %yv = tt.load %yb : tensor<4x!tt.ptr<i8>>
    %y1 = arith.cmpi ne, %yv, %cst : tensor<4xi8>
    %sum = arith.ori %x1, %y1 : tensor<4xi1>
    %Z_s = tt.splat %Z : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %zp = tt.addptr %Z_s, %off : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %zb = tt.bitcast %zp : tensor<4x!tt.ptr<i1>> -> tensor<4x!tt.ptr<i8>>
    %out = arith.extui %sum : tensor<4xi1> to tensor<4xi8>
    tt.store %zb, %out : tensor<4x!tt.ptr<i8>>
    tt.return
  }
}

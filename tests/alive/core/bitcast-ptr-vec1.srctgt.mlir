// Ported from Alive2: alive-tv/bitcast/ptr-vec1.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i64>, %v: !tt.ptr<i8>) -> tensor<1x!tt.ptr<i8>> {
    %vi = tt.ptr_to_int %v : !tt.ptr<i8> -> i64
    tt.store %p, %vi : !tt.ptr<i64>
    %sp = tt.splat %p : !tt.ptr<i64> -> tensor<1x!tt.ptr<i64>>
    %li = tt.load %sp : tensor<1x!tt.ptr<i64>>
    %l = tt.int_to_ptr %li : tensor<1xi64> -> tensor<1x!tt.ptr<i8>>
    tt.return %l : tensor<1x!tt.ptr<i8>>
  }
  tt.func public @tgt(%p: !tt.ptr<i64>, %v: !tt.ptr<i8>) -> tensor<1x!tt.ptr<i8>> {
    %vi = tt.ptr_to_int %v : !tt.ptr<i8> -> i64
    tt.store %p, %vi : !tt.ptr<i64>
    %l = tt.splat %v : !tt.ptr<i8> -> tensor<1x!tt.ptr<i8>>
    tt.return %l : tensor<1x!tt.ptr<i8>>
  }
}

// Ported from Alive2: alive-tv/bugs/pr45210.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%g: !tt.ptr<i16>, %X: i64) -> i1 {
    %k0 = arith.constant 0 : i64
    %v0 = arith.constant 35 : i16
    %gp0 = tt.addptr %g, %k0 : !tt.ptr<i16>, i64
    %gl0 = tt.load %gp0 : !tt.ptr<i16>
    %gc0 = arith.cmpi eq, %gl0, %v0 : i16
    llvm.intr.assume %gc0 : i1
    %k1 = arith.constant 1 : i64
    %v1 = arith.constant 82 : i16
    %gp1 = tt.addptr %g, %k1 : !tt.ptr<i16>, i64
    %gl1 = tt.load %gp1 : !tt.ptr<i16>
    %gc1 = arith.cmpi eq, %gl1, %v1 : i16
    llvm.intr.assume %gc1 : i1
    %k2 = arith.constant 2 : i64
    %v2 = arith.constant 69 : i16
    %gp2 = tt.addptr %g, %k2 : !tt.ptr<i16>, i64
    %gl2 = tt.load %gp2 : !tt.ptr<i16>
    %gc2 = arith.cmpi eq, %gl2, %v2 : i16
    llvm.intr.assume %gc2 : i1
    %k3 = arith.constant 3 : i64
    %v3 = arith.constant 81 : i16
    %gp3 = tt.addptr %g, %k3 : !tt.ptr<i16>, i64
    %gl3 = tt.load %gp3 : !tt.ptr<i16>
    %gc3 = arith.cmpi eq, %gl3, %v3 : i16
    llvm.intr.assume %gc3 : i1
    %k4 = arith.constant 4 : i64
    %v4 = arith.constant 85 : i16
    %gp4 = tt.addptr %g, %k4 : !tt.ptr<i16>, i64
    %gl4 = tt.load %gp4 : !tt.ptr<i16>
    %gc4 = arith.cmpi eq, %gl4, %v4 : i16
    llvm.intr.assume %gc4 : i1
    %k5 = arith.constant 5 : i64
    %v5 = arith.constant 73 : i16
    %gp5 = tt.addptr %g, %k5 : !tt.ptr<i16>, i64
    %gl5 = tt.load %gp5 : !tt.ptr<i16>
    %gc5 = arith.cmpi eq, %gl5, %v5 : i16
    llvm.intr.assume %gc5 : i1
    %k6 = arith.constant 6 : i64
    %v6 = arith.constant 82 : i16
    %gp6 = tt.addptr %g, %k6 : !tt.ptr<i16>, i64
    %gl6 = tt.load %gp6 : !tt.ptr<i16>
    %gc6 = arith.cmpi eq, %gl6, %v6 : i16
    llvm.intr.assume %gc6 : i1
    %k7 = arith.constant 7 : i64
    %v7 = arith.constant 69 : i16
    %gp7 = tt.addptr %g, %k7 : !tt.ptr<i16>, i64
    %gl7 = tt.load %gp7 : !tt.ptr<i16>
    %gc7 = arith.cmpi eq, %gl7, %v7 : i16
    llvm.intr.assume %gc7 : i1
    %k8 = arith.constant 8 : i64
    %v8 = arith.constant 68 : i16
    %gp8 = tt.addptr %g, %k8 : !tt.ptr<i16>, i64
    %gl8 = tt.load %gp8 : !tt.ptr<i16>
    %gc8 = arith.cmpi eq, %gl8, %v8 : i16
    llvm.intr.assume %gc8 : i1
    %k9 = arith.constant 9 : i64
    %v9 = arith.constant 0 : i16
    %gp9 = tt.addptr %g, %k9 : !tt.ptr<i16>, i64
    %gl9 = tt.load %gp9 : !tt.ptr<i16>
    %gc9 = arith.cmpi eq, %gl9, %v9 : i16
    llvm.intr.assume %gc9 : i1
    %c0 = arith.constant 0 : i16
    %P = tt.addptr %g, %X : !tt.ptr<i16>, i64
    %Q = tt.load %P : !tt.ptr<i16>
    %R = arith.cmpi eq, %Q, %c0 : i16
    tt.return %R : i1
  }
  tt.func public @tgt(%g: !tt.ptr<i16>, %X: i64) -> i1 {
    %k0 = arith.constant 0 : i64
    %v0 = arith.constant 35 : i16
    %gp0 = tt.addptr %g, %k0 : !tt.ptr<i16>, i64
    %gl0 = tt.load %gp0 : !tt.ptr<i16>
    %gc0 = arith.cmpi eq, %gl0, %v0 : i16
    llvm.intr.assume %gc0 : i1
    %k1 = arith.constant 1 : i64
    %v1 = arith.constant 82 : i16
    %gp1 = tt.addptr %g, %k1 : !tt.ptr<i16>, i64
    %gl1 = tt.load %gp1 : !tt.ptr<i16>
    %gc1 = arith.cmpi eq, %gl1, %v1 : i16
    llvm.intr.assume %gc1 : i1
    %k2 = arith.constant 2 : i64
    %v2 = arith.constant 69 : i16
    %gp2 = tt.addptr %g, %k2 : !tt.ptr<i16>, i64
    %gl2 = tt.load %gp2 : !tt.ptr<i16>
    %gc2 = arith.cmpi eq, %gl2, %v2 : i16
    llvm.intr.assume %gc2 : i1
    %k3 = arith.constant 3 : i64
    %v3 = arith.constant 81 : i16
    %gp3 = tt.addptr %g, %k3 : !tt.ptr<i16>, i64
    %gl3 = tt.load %gp3 : !tt.ptr<i16>
    %gc3 = arith.cmpi eq, %gl3, %v3 : i16
    llvm.intr.assume %gc3 : i1
    %k4 = arith.constant 4 : i64
    %v4 = arith.constant 85 : i16
    %gp4 = tt.addptr %g, %k4 : !tt.ptr<i16>, i64
    %gl4 = tt.load %gp4 : !tt.ptr<i16>
    %gc4 = arith.cmpi eq, %gl4, %v4 : i16
    llvm.intr.assume %gc4 : i1
    %k5 = arith.constant 5 : i64
    %v5 = arith.constant 73 : i16
    %gp5 = tt.addptr %g, %k5 : !tt.ptr<i16>, i64
    %gl5 = tt.load %gp5 : !tt.ptr<i16>
    %gc5 = arith.cmpi eq, %gl5, %v5 : i16
    llvm.intr.assume %gc5 : i1
    %k6 = arith.constant 6 : i64
    %v6 = arith.constant 82 : i16
    %gp6 = tt.addptr %g, %k6 : !tt.ptr<i16>, i64
    %gl6 = tt.load %gp6 : !tt.ptr<i16>
    %gc6 = arith.cmpi eq, %gl6, %v6 : i16
    llvm.intr.assume %gc6 : i1
    %k7 = arith.constant 7 : i64
    %v7 = arith.constant 69 : i16
    %gp7 = tt.addptr %g, %k7 : !tt.ptr<i16>, i64
    %gl7 = tt.load %gp7 : !tt.ptr<i16>
    %gc7 = arith.cmpi eq, %gl7, %v7 : i16
    llvm.intr.assume %gc7 : i1
    %k8 = arith.constant 8 : i64
    %v8 = arith.constant 68 : i16
    %gp8 = tt.addptr %g, %k8 : !tt.ptr<i16>, i64
    %gl8 = tt.load %gp8 : !tt.ptr<i16>
    %gc8 = arith.cmpi eq, %gl8, %v8 : i16
    llvm.intr.assume %gc8 : i1
    %k9 = arith.constant 9 : i64
    %v9 = arith.constant 0 : i16
    %gp9 = tt.addptr %g, %k9 : !tt.ptr<i16>, i64
    %gl9 = tt.load %gp9 : !tt.ptr<i16>
    %gc9 = arith.cmpi eq, %gl9, %v9 : i16
    llvm.intr.assume %gc9 : i1
    %c9 = arith.constant 9 : i64
    %R = arith.cmpi eq, %X, %c9 : i64
    tt.return %R : i1
  }
}

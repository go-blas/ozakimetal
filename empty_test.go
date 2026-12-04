package ozakimetal

import "testing"

// An empty product (m == 0 or n == 0) is a quick return: nothing is read or
// written, so leading dimensions and slice lengths that would refuse a real
// product are not examined, and no work (no allocation) is done.
func TestEmptyProductIsAQuickReturn(t *testing.T) {
	cases := []struct {
		name string
		m, n int
	}{{"m=0", 0, 3}, {"n=0", 3, 0}, {"both", 0, 0}}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// ld values below k and n and nil slices: refused if m, n > 0.
			if err := checkArgs(tc.m, tc.n, 4, nil, 0, nil, 0, nil, 0); err != nil {
				t.Fatalf("checkArgs refused an empty product: %v", err)
			}
			// The same arguments with a non-empty shape are refused, so the
			// quick return is what lets them through.
			if err := checkArgs(3, 3, 4, nil, 0, nil, 0, nil, 0); err == nil {
				t.Fatal("checkArgs accepted bad arguments for a non-empty product")
			}
			mod := Model{Kc: KC}
			if err := mod.MatMul(tc.m, tc.n, 4, nil, 0, nil, 0, nil, 0); err != nil {
				t.Fatalf("Model.MatMul refused an empty product: %v", err)
			}
			a := make([]int16, 12)
			c := make([]int32, 12)
			allocs := testing.AllocsPerRun(20, func() {
				_ = mod.MatMul(tc.m, tc.n, 4, a, 4, a, 4, c, 4)
			})
			if allocs != 0 {
				t.Fatalf("Model.MatMul on an empty product allocated %v times, want 0", allocs)
			}
		})
	}
}

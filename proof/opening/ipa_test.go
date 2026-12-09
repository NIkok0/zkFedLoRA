package opening

import "testing"

func TestJointGeneratorFoldMatchesSeparateMultiplications(t *testing.T) {
	b, err := newBasis(8)
	if err != nil {
		t.Fatal(err)
	}
	points := b.g
	points[0], points[5] = point{}, point{}
	points[6].Neg(&points[2])
	context := newTranscript("test-generator-fold")
	for i := 0; i < 8; i++ {
		left := context.challenge("left")
		right := context.challenge("right")
		folded := foldPoints(points, left, right)
		for j, got := range folded {
			want := addPoint(scalePoint(points[j], left), scalePoint(points[len(folded)+j], right))
			if !got.Equal(&want) {
				t.Fatalf("fold challenge %d, point %d differs from separate multiplications", i, j)
			}
		}
	}
}

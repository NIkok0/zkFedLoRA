package processmetrics

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// PeakRSSKiB reads the Linux executable's RSS high-water mark.
func PeakRSSKiB() (uint64, error) {
	raw, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, err
	}
	for _, line := range strings.Split(string(raw), "\n") {
		fields := strings.Fields(line)
		if len(fields) == 3 && fields[0] == "VmHWM:" && fields[2] == "kB" {
			return strconv.ParseUint(fields[1], 10, 64)
		}
	}
	return 0, fmt.Errorf("process RSS high-water mark unavailable")
}

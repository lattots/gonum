.PHONY: test bench

test:
	go test -race ./...

bench:
	go test ./mat -bench='BenchmarkMul' -benchmem --benchtime=10s

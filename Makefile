.PHONY: build clean debug
build:
	mkdir -p build
	cmake -Bbuild -S. .
	cmake --build build -- -j$(nproc)
debug:
	mkdir -p build
	cmake -Bbuild -S. -DCMAKE_BUILD_TYPE=Debug .
	cmake --build build -- -j$(nproc)
clean:
	rm -rf build

// Standalone arithmetic and Sumcheck benchmark for the pinned VeriLoRA tree.
// All inputs are synthetic. The same-process checks use the full operands.
#include "zkfc.cuh"

#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;

struct Result {
    std::vector<Fr_t> values;
    double matrix_ms;
    double sumcheck_ms;
    std::size_t polynomial_count;
};

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint dimension(const char* text) {
    std::size_t end = 0;
    const auto value = std::stoull(text, &end);
    if (text[end] != '\0' || value == 0 || value > 8192 || (value & (value - 1))) {
        throw std::invalid_argument("dimensions must be powers of two in [1, 8192]");
    }
    return static_cast<uint>(value);
}

FrTensor fixture(uint size, std::mt19937& rng) {
    std::vector<int> values(size);
    for (auto& value : values) {
        value = static_cast<int>(rng() % 201) - 100;
    }
    return FrTensor(size, values.data());
}

std::vector<Fr_t> point(uint dimension, std::mt19937& rng) {
    std::vector<Fr_t> result(ceilLog2(dimension));
    for (auto& coordinate : result) {
        coordinate = Fr_t{{static_cast<uint>(rng()), 0, 0, 0, 0, 0, 0, 0}};
    }
    return result;
}

std::size_t check_product(const FrTensor& a, const FrTensor& b, const FrTensor& c,
                          uint rows, uint inner, uint columns, std::mt19937& rng) {
    const auto u = point(rows, rng);
    const auto w = point(inner, rng);
    const auto v = point(columns, rng);
    const auto left = a.partial_me(u, rows, inner);
    const auto right = b.partial_me(v, columns, 1);
    const auto claim = c.multi_dim_me({u, v}, {rows, columns});
    std::vector<Polynomial> transcript;
    const auto reduced_claim = zkip(claim, left, right, w, transcript);
    const auto terminal = a.multi_dim_me({u, w}, {rows, inner})
                         * b.multi_dim_me({w, v}, {inner, columns});
    if (reduced_claim != terminal || transcript.size() != w.size()) {
        throw std::runtime_error("matrix product relation check failed");
    }
    return transcript.size();
}

Result run(const FrTensor& xt, const FrTensor& g, const FrTensor& at,
           uint n, uint d, uint r, bool low_rank) {
    const auto matrix_start = Clock::now();
    const auto middle = low_rank ? FrTensor::matmul(g, at, n, d, r)
                                 : FrTensor::matmul(xt, g, d, n, d);
    const auto output = low_rank ? FrTensor::matmul(xt, middle, d, n, r)
                                 : FrTensor::matmul(middle, at, d, d, r);
    cuda_check(cudaDeviceSynchronize());
    const auto matrix_ms = milliseconds_since(matrix_start);

    std::mt19937 challenge_rng(1);
    const auto check_start = Clock::now();
    std::size_t messages;
    if (low_rank) {
        messages = check_product(g, at, middle, n, d, r, challenge_rng);
        messages += check_product(xt, middle, output, d, n, r, challenge_rng);
    } else {
        messages = check_product(xt, g, middle, d, n, d, challenge_rng);
        messages += check_product(middle, at, output, d, d, r, challenge_rng);
    }
    cuda_check(cudaDeviceSynchronize());
    const auto relation_ms = milliseconds_since(check_start);

    std::vector<Fr_t> values(output.size);
    cuda_check(cudaMemcpy(values.data(), output.gpu_data, values.size() * sizeof(Fr_t),
                          cudaMemcpyDeviceToHost));
    return {std::move(values), matrix_ms, relation_ms, messages};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1 && argc != 4) {
            throw std::invalid_argument("usage: verilora-gradient-bench [tokens hidden rank]");
        }
        const uint n = argc == 4 ? dimension(argv[1]) : 128;
        const uint d = argc == 4 ? dimension(argv[2]) : 512;
        const uint r = argc == 4 ? dimension(argv[3]) : 8;
        std::mt19937 input_rng(20261209);
        const auto xt = fixture(d * n, input_rng);
        const auto g = fixture(n * d, input_rng);
        const auto at = fixture(d * r, input_rng);

        // Both paths warm up on the same fixture before measurement.
        run(xt, g, at, n, d, r, false);
        run(xt, g, at, n, d, r, true);
        std::cout << "tokens,hidden,rank,trial,path,matrix_ms,sumcheck_with_mle_ms,polynomials\n";
        for (int trial = 1; trial <= 5; ++trial) {
            const bool low_rank_first = trial % 2 == 0;
            const auto first = run(xt, g, at, n, d, r, low_rank_first);
            const auto second = run(xt, g, at, n, d, r, !low_rank_first);
            if (first.values != second.values) {
                throw std::runtime_error("dense and low-rank outputs disagree");
            }
            for (const bool low_rank : {false, true}) {
                const auto& result = low_rank == low_rank_first ? first : second;
                std::cout << n << ',' << d << ',' << r << ',' << trial << ','
                          << (low_rank ? "low_rank" : "dense") << ',' << result.matrix_ms
                          << ',' << result.sumcheck_ms << ',' << result.polynomial_count << '\n';
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

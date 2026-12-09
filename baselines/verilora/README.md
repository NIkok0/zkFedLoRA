# VeriLoRA 对照基线

参考实现固定在 [VeriLoRA 7cc0977](https://github.com/plan-lab-szu/VeriLoRA/tree/7cc0977917f80571542c307ed6d4344518a0d801)。本目录保存独立编写的 CPU 核对脚本和 CUDA 微基准。

~~~sh
python3 verilora_reference.py
~~~

CPU 脚本验证有限域梯度重排、Sumcheck 关系和逐阶段 Q16 舍入反例。CUDA 微基准复用原仓库的 `FrTensor::matmul`、`partial_me` 和 `zkfc.cu::zkip`，使用合成输入，检查有限域输出逐元素一致。CUDA 编译与设备计时仍待环境适配。

在 V100 环境中，从本目录构建。设备架构参数按实际 GPU 设置。

~~~bash
git clone https://github.com/plan-lab-szu/VeriLoRA.git verilora-upstream
git -C verilora-upstream checkout --detach 7cc0977917f80571542c307ed6d4344518a0d801
repo="$PWD/verilora-upstream"
compiler="$(command -v nvcc)"
arch=sm_70
objects=(bls12-381.o ioutils.o commitment.o fr-tensor.o g1-tensor.o proof.o
  zkrelu.o zkfc.o tlookup.o polynomial.o zksoftmax.o rescaling.o timer.o)
make -C "$repo" NVCC="$compiler" ARCH="$arch" "${objects[@]}"
"$compiler" -arch="$arch" -std=c++17 -O2 -I"$repo" -dc \
  verilora_gradient_bench.cu -o verilora_gradient_bench.o
"$compiler" -arch="$arch" verilora_gradient_bench.o \
  "${objects[@]/#/$repo/}" -o verilora-gradient-bench
./verilora-gradient-bench 128 512 8
./verilora-gradient-bench 128 4096 8
~~~


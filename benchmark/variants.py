"""Derive two cache-free experiments from the pinned Apple SGEMM source."""

from pathlib import Path
import shutil

base, pr, scratch, eager = (Path("build") / variant for variant in "ABCD")
core = Path("src/mikiri/core")
shutil.copytree(base, scratch)
for name in ["CMakeLists.txt", core / "gemm.hpp", core / "gemm.cpp"]:
    shutil.copy(pr / name, scratch / name)


def splice(path, begin, end, replacement):
    source = path.read_text()
    left = source.index(begin)
    right = source.index(end, left)
    path.write_text(source[:left] + replacement + source[right:])


cpp = scratch / core / "gemm.cpp"
splice(cpp, "// Apple Silicon: Accelerate", "void accelerate_gemm(", """\
const float* widened_weights(const uint16_t* B, size_t count) {
    thread_local std::vector<float> scratch;
    if (scratch.size() < count) scratch.resize(count);
    for (size_t i = 0; i < count; ++i) scratch[i] = bf16_to_f32(B[i]);
    return scratch.data();
}

""")
splice(cpp, "#if MIKIRI_ACCELERATE\nvoid register_weight_storage", "#ifndef MIKIRI_GEMM", "")
splice(scratch / core / "gemm.hpp", "#if MIKIRI_ACCELERATE", "}  // namespace mikiri", "")

# Keep validation, original package digest and ring dtype. Bind each tensor
# to its own model-owned FP32 array and drop all raw package views at load.
shutil.copytree(scratch, eager)
header = eager / core / "model.hpp"
header.write_text(header.read_text().replace(
    "    std::vector<uint8_t> storage_;",
    "    std::vector<uint8_t> storage_;\n    std::vector<std::vector<float>> weights_;",
))
path = eager / core / "model.cpp"
source = path.read_text().replace(
    "    const std::unordered_map<std::string, TensorView>& map,",
    "    std::vector<std::vector<float>>& weights,\n    const std::unordered_map<std::string, TensorView>& map,",
).replace("return require_tensor(map,", "return require_tensor(weights, map,")
source = source.replace('tensors_, ', 'weights_, tensors_, ')
source = source.replace("    return tv;", """\
    auto& data = weights.emplace_back(static_cast<size_t>(tv.numel()));
    if (tv.dtype == DType::BF16) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = bf16_to_f32_scalar(tv.bf16()[i]);
    } else {
        std::memcpy(data.data(), tv.data, tv.nbytes);
    }
    return TensorView{DType::F32, tv.shape, reinterpret_cast<const uint8_t*>(data.data()),
                      data.size() * sizeof(float)};""")
path.write_text(source.replace("    model->identity_ = hash.digest();", """\
    model->identity_ = hash.digest();
    model->tensors_.clear();
    std::vector<uint8_t>().swap(model->storage_);"""))

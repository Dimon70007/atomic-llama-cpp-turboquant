// TASK-116: the indexed-bias fallback decision must use the layer device.
// Known bug: it uses the first accelerator in the scheduler instead.
// Needs two accelerator devices; exits 77 when unavailable.

#include <cstdio>
#include <vector>

#include "ggml-backend.h"
#include "llama-graph.h"

int main(void) {
    ggml_backend_load_all();

    const size_t dev_count = ggml_backend_dev_count();
    std::printf("TASK-116: %zu backend devices\n", dev_count);
    if (dev_count < 2) {
        std::printf("TASK-116 SKIP: fewer than two backend devices\n");
        return 77;
    }

    std::vector<ggml_backend_dev_t> accel_devs;
    ggml_backend_dev_t cpu_dev = nullptr;
    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu_dev = dev;
        } else {
            accel_devs.push_back(dev);
        }
    }
    if (accel_devs.size() < 2 || !cpu_dev) {
        std::printf("TASK-116 SKIP: need two accelerator devices and a CPU device, got %zu accelerators\n", accel_devs.size());
        return 77;
    }

    std::vector<ggml_backend_t> backends;
    for (size_t i = 0; i < 2; ++i) {
        ggml_backend_t backend = ggml_backend_dev_init(accel_devs[i], nullptr);
        if (!backend) {
            std::printf("TASK-116 SKIP: cannot init device %s\n", ggml_backend_dev_name(accel_devs[i]));
            return 77;
        }
        backends.push_back(backend);
    }
    ggml_backend_t backend_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    if (!backend_cpu) {
        std::printf("TASK-116 SKIP: cannot init CPU device\n");
        return 77;
    }
    backends.push_back(backend_cpu); // scheduler requires CPU last

    ggml_backend_sched_t sched = ggml_backend_sched_new(
            backends.data(), nullptr, backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (!sched) {
        std::printf("TASK-116 SKIP: cannot create backend scheduler\n");
        return 77;
    }

    ggml_backend_dev_t layer_dev = accel_devs[1];
    ggml_backend_dev_t decision_dev = llm_graph_indexed_bias_decision_dev(sched, nullptr, layer_dev);
    std::printf("TASK-116 layer_dev=%s decision_dev=%s\n",
            ggml_backend_dev_name(layer_dev), ggml_backend_dev_name(decision_dev));

    ggml_backend_sched_free(sched);
    for (ggml_backend_t backend : backends) {
        ggml_backend_free(backend);
    }

    if (decision_dev != layer_dev) {
        std::printf("TASK-116 FAIL: known bug at src/llama-graph.cpp:2705: "
                    "indexed-bias fallback decision uses the first accelerator from the scheduler "
                    "instead of the layer device\n");
        return 1;
    }

    std::printf("TASK-116 PASS\n");
    return 0;
}

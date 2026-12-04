// C ABI over the copy engine of Gufo v0.36.0 (src/core/hip/copy_engine.cpp:
// the HSA class nearly verbatim) and its EngineReadable
// (src/core/hip/snapshot_copy.hip, verbatim). The Rust handle is in
// src/runtime/hip/src/copy_engine.rs, the transfer leases that copy on it in
// src/runtime/hip/src/cache_backing.rs.
//
// Copies into device memory on one of the GPU's SDMA copy engines (HSA async
// copy), outside every HIP stream and compute queue. Beside running decode
// graphs, a copy kernel or copy on a stream that shares a hardware queue with
// them completes only after the whole graph, and one on a queue of its own
// costs a compute queue and doubles decode step time while it runs; the
// engine does neither (2.2 GB at 57-70 GB/s beside decode, steps unchanged).
// It reads and writes by GPU virtual address, so both sides must be device
// memory or host memory the device maps at its own address. A copy is not
// ordered against any stream: the caller makes sure nothing else writes its
// destination or source until its fence clears.
//
// ROCr is not linked: its functions are resolved from the runtime HIP
// already loaded (libamdhip64 needs libhsa-runtime64.so.1; RTLD_NOLOAD never
// loads a second one), with the types and signatures of the installed
// headers (decltype), as in Gufo. Without the runtime, the device's agents
// or an SDMA engine there is no engine, and restores keep HIP streams.

#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

namespace {
// ROCr, already loaded by HIP: the same soname resolves to that runtime, so
// no second copy is linked or loaded.
constexpr const char* kRuntime = "libhsa-runtime64.so.1";

class HsaCopyEngine final {
public:
  // Null when the runtime, the device's agents or an SDMA engine is missing.
  static HsaCopyEngine* Create() noexcept {
    auto* engine = new (std::nothrow) HsaCopyEngine;
    if (engine && engine->Open())
      return engine;
    delete engine;
    return nullptr;
  }
  ~HsaCopyEngine() {
    if (runtime_)
      (void)dlclose(runtime_);
  }
  HsaCopyEngine(const HsaCopyEngine&) = delete;
  HsaCopyEngine& operator=(const HsaCopyEngine&) = delete;
  // False when the runtime cannot create one.
  bool CreateFence(std::uint64_t* fence) noexcept {
    hsa_signal_t signal{};
    if (create_(0, 0, nullptr, &signal) != HSA_STATUS_SUCCESS)
      return false;
    *fence = signal.handle;
    return true;
  }
  void DestroyFence(std::uint64_t fence) noexcept {
    (void)destroy_(hsa_signal_t{fence});
  }
  // Queues a copy that `fence` counts until the engine finishes it. False
  // when the runtime refused it; nothing was queued then.
  bool Copy(void* destination, const void* source, std::size_t bytes,
            std::uint64_t fence) noexcept {
    const hsa_signal_t signal{fence};
    // The engine decrements the signal once the copy lands.
    add_(signal, 1);
    // Every copy names the CPU as the source agent: ROCr then queues it on
    // the GPU's host-to-device SDMA engine, for device sources too (the
    // engine reads by GPU virtual address). A GPU source agent would take a
    // blit kernel on a compute queue of ROCr's own, or a second SDMA queue.
    if (copy_(destination, gpu_, source, cpu_, bytes, 0, nullptr, signal,
              engine_, true) == HSA_STATUS_SUCCESS)
      return true;
    subtract_(signal, 1);
    return false;
  }
  // Whether every copy `fence` counts has finished.
  bool Done(std::uint64_t fence) const noexcept {
    return load_(hsa_signal_t{fence}) == 0;
  }
  // Waits until it is, sleeping rather than spinning.
  void Wait(std::uint64_t fence) noexcept {
    const hsa_signal_t signal{fence};
    // A wait may return early; only the value says the copies landed.
    while (load_(signal) != 0)
      (void)wait_(signal, HSA_SIGNAL_CONDITION_EQ, 0,
                  std::numeric_limits<std::uint64_t>::max(),
                  HSA_WAIT_STATE_BLOCKED);
  }

private:
  HsaCopyEngine() = default;
  template<typename Function>
  bool Resolve(Function& function, const char* name) noexcept {
    function = reinterpret_cast<Function>(dlsym(runtime_, name));
    return function != nullptr;
  }
  bool Open() noexcept {
    runtime_ = dlopen(kRuntime, RTLD_NOW | RTLD_NOLOAD);
    if (!runtime_)
      return false;
    decltype(&hsa_init) init{};
    decltype(&hsa_iterate_agents) iterate{};
    decltype(&hsa_amd_memory_copy_engine_status) status{};
    if (!Resolve(init, "hsa_init") || !Resolve(iterate, "hsa_iterate_agents") ||
        !Resolve(agent_info_, "hsa_agent_get_info") ||
        !Resolve(status, "hsa_amd_memory_copy_engine_status") ||
        !Resolve(create_, "hsa_signal_create") ||
        !Resolve(destroy_, "hsa_signal_destroy") ||
        !Resolve(add_, "hsa_signal_add_relaxed") ||
        !Resolve(subtract_, "hsa_signal_subtract_relaxed") ||
        !Resolve(load_, "hsa_signal_load_scacquire") ||
        !Resolve(wait_, "hsa_signal_wait_scacquire") ||
        !Resolve(copy_, "hsa_amd_memory_async_copy_on_engine"))
      return false;
    // HIP holds its own reference; this one keeps the runtime up for the
    // process, as the engine does.
    if (init() != HSA_STATUS_SUCCESS)
      return false;
    int device = 0, bus = 0, slot = 0, domain = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, device) !=
            hipSuccess ||
        hipDeviceGetAttribute(&slot, hipDeviceAttributePciDeviceId, device) !=
            hipSuccess ||
        hipDeviceGetAttribute(&domain, hipDeviceAttributePciDomainID, device) !=
            hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    bus_ = static_cast<std::uint32_t>(bus);
    slot_ = static_cast<std::uint32_t>(slot);
    domain_ = static_cast<std::uint32_t>(domain);
    if (iterate(&HsaCopyEngine::Visit, this) != HSA_STATUS_SUCCESS ||
        !gpu_.handle || !cpu_.handle)
      return false;
    std::uint32_t engines = 0;
    if (status(gpu_, cpu_, &engines) != HSA_STATUS_SUCCESS || !engines)
      return false;
    // One engine, so every restore shares one SDMA queue.
    engine_ = static_cast<hsa_amd_sdma_engine_id_t>(engines & -engines);
    return true;
  }
  static hsa_status_t Visit(hsa_agent_t agent, void* data) {
    auto& self = *static_cast<HsaCopyEngine*>(data);
    hsa_device_type_t type{};
    if (self.agent_info_(agent, HSA_AGENT_INFO_DEVICE, &type) !=
        HSA_STATUS_SUCCESS)
      return HSA_STATUS_SUCCESS;
    if (type == HSA_DEVICE_TYPE_CPU && !self.cpu_.handle)
      self.cpu_ = agent;
    if (type != HSA_DEVICE_TYPE_GPU || self.gpu_.handle)
      return HSA_STATUS_SUCCESS;
    // The agent at HIP's device's PCI address: bus, device, function bits.
    std::uint32_t bdf = 0, domain = 0;
    if (self.agent_info_(
            agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),
            &bdf) == HSA_STATUS_SUCCESS &&
        self.agent_info_(
            agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN),
            &domain) == HSA_STATUS_SUCCESS &&
        (bdf >> 8) == self.bus_ && ((bdf >> 3) & 0x1f) == self.slot_ &&
        domain == self.domain_)
      self.gpu_ = agent;
    return HSA_STATUS_SUCCESS;
  }

  void* runtime_{};
  decltype(&hsa_agent_get_info) agent_info_{};
  decltype(&hsa_signal_create) create_{};
  decltype(&hsa_signal_destroy) destroy_{};
  decltype(&hsa_signal_add_relaxed) add_{};
  decltype(&hsa_signal_subtract_relaxed) subtract_{};
  decltype(&hsa_signal_load_scacquire) load_{};
  decltype(&hsa_signal_wait_scacquire) wait_{};
  decltype(&hsa_amd_memory_async_copy_on_engine) copy_{};
  hsa_agent_t gpu_{}, cpu_{};
  hsa_amd_sdma_engine_id_t engine_{};
  std::uint32_t bus_{}, slot_{}, domain_{};
};

// Bytes from `source` the copy engine reaches at that address, all inside one
// HIP allocation or registration; zero when it cannot reach `source`.
std::size_t EngineReadable(const unsigned char* source, std::size_t bytes) {
  auto* pointer = const_cast<unsigned char*>(source);
  hipPointerAttribute_t attributes{};
  void* start{};
  std::size_t size{};
  if (hipPointerGetAttributes(&attributes, pointer) != hipSuccess ||
      hipPointerGetAttribute(&start, HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                             pointer) != hipSuccess ||
      hipPointerGetAttribute(&size, HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
                             pointer) != hipSuccess) {
    (void)hipGetLastError();
    return 0;
  }
  const bool readable =
      attributes.type == hipMemoryTypeDevice ||
      (attributes.type == hipMemoryTypeHost &&
       attributes.devicePointer == static_cast<void*>(pointer));
  const auto* first = static_cast<const unsigned char*>(start);
  if (!readable || source < first || source >= first + size)
    return 0;
  return std::min<std::size_t>(bytes, first + size - source);
}
}  // namespace

extern "C" {

// The current HIP device's copy engine; null where the runtime has none.
// Never destroyed: fences may be released during exit. The caller opens it
// once per process.
void* gufo_hip_copy_engine_open() noexcept {
  return HsaCopyEngine::Create();
}

// 1 with a new fence in `fence`, 0 when the runtime cannot create one.
std::int32_t gufo_hip_copy_engine_create_fence(void* engine,
                                               std::uint64_t* fence) noexcept {
  return static_cast<HsaCopyEngine*>(engine)->CreateFence(fence) ? 1 : 0;
}

void gufo_hip_copy_engine_destroy_fence(void* engine,
                                        std::uint64_t fence) noexcept {
  static_cast<HsaCopyEngine*>(engine)->DestroyFence(fence);
}

// 1 when queued, 0 when the runtime refused the copy (nothing queued).
std::int32_t gufo_hip_copy_engine_copy(void* engine, void* destination,
                                       const void* source, std::size_t bytes,
                                       std::uint64_t fence) noexcept {
  return static_cast<HsaCopyEngine*>(engine)->Copy(destination, source, bytes,
                                                   fence)
             ? 1
             : 0;
}

std::int32_t gufo_hip_copy_engine_done(const void* engine,
                                       std::uint64_t fence) noexcept {
  return static_cast<const HsaCopyEngine*>(engine)->Done(fence) ? 1 : 0;
}

void gufo_hip_copy_engine_wait(void* engine, std::uint64_t fence) noexcept {
  static_cast<HsaCopyEngine*>(engine)->Wait(fence);
}

std::size_t gufo_hip_engine_readable(const void* address,
                                     std::size_t bytes) noexcept {
  return EngineReadable(static_cast<const unsigned char*>(address), bytes);
}

}  // extern "C"

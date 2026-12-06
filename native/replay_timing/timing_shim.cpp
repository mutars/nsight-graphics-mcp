#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

#pragma comment(linker, "/EXPORT:D3D12CreateDevice=ShimD3D12CreateDevice,@101")
#pragma comment(linker, "/EXPORT:D3D12CoreCreateLayeredDevice=d3d12_sys.D3D12CoreCreateLayeredDevice,@103")
#pragma comment(linker, "/EXPORT:D3D12CoreGetLayeredDeviceSize=d3d12_sys.D3D12CoreGetLayeredDeviceSize,@104")
#pragma comment(linker, "/EXPORT:D3D12CoreRegisterLayers=d3d12_sys.D3D12CoreRegisterLayers,@105")
#pragma comment(linker, "/EXPORT:D3D12CreateRootSignatureDeserializer=d3d12_sys.D3D12CreateRootSignatureDeserializer,@106")
#pragma comment(linker, "/EXPORT:D3D12CreateVersionedRootSignatureDeserializer=d3d12_sys.D3D12CreateVersionedRootSignatureDeserializer,@107")
#pragma comment(linker, "/EXPORT:D3D12DeviceRemovedExtendedData=d3d12_sys.D3D12DeviceRemovedExtendedData,@108")
#pragma comment(linker, "/EXPORT:D3D12EnableExperimentalFeatures=d3d12_sys.D3D12EnableExperimentalFeatures,@109")
#pragma comment(linker, "/EXPORT:D3D12GetDebugInterface=d3d12_sys.D3D12GetDebugInterface,@102")
#pragma comment(linker, "/EXPORT:D3D12GetInterface=d3d12_sys.D3D12GetInterface,@110")
#pragma comment(linker, "/EXPORT:D3D12PIXEventsReplaceBlock=d3d12_sys.D3D12PIXEventsReplaceBlock,@111")
#pragma comment(linker, "/EXPORT:D3D12PIXGetThreadInfo=d3d12_sys.D3D12PIXGetThreadInfo,@112")
#pragma comment(linker, "/EXPORT:D3D12PIXNotifyWakeFromFenceSignal=d3d12_sys.D3D12PIXNotifyWakeFromFenceSignal,@113")
#pragma comment(linker, "/EXPORT:D3D12PIXReportCounter=d3d12_sys.D3D12PIXReportCounter,@114")
#pragma comment(linker, "/EXPORT:D3D12SerializeRootSignature=d3d12_sys.D3D12SerializeRootSignature,@115")
#pragma comment(linker, "/EXPORT:D3D12SerializeVersionedRootSignature=d3d12_sys.D3D12SerializeVersionedRootSignature,@116")
#pragma comment(linker, "/EXPORT:GetBehaviorValue=d3d12_sys.GetBehaviorValue,@117")
#pragma comment(linker, "/EXPORT:SetAppCompatStringPointer=d3d12_sys.SetAppCompatStringPointer,@100")
#pragma comment(linker, "/EXPORT:D3D12Ordinal99=d3d12_sys.#99,@99,NONAME")

namespace
{

    constexpr UINT kQueryCapacity = 1u << 16;
    constexpr int kExecuteCommandListsSlot = 10;
    constexpr DWORD kIdleWaitMs = 30000;

    using CreateDeviceFn = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    using ExecuteCommandListsFn = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);

    struct QueueTiming
    {
        uint32_t id {};
        D3D12_COMMAND_LIST_TYPE type {};
        ComPtr<ID3D12Device> device;
        ComPtr<ID3D12QueryHeap> heap;
        ComPtr<ID3D12Resource> readback;
        const uint64_t* stamps {};
        ComPtr<ID3D12Fence> fence;
        HANDLE fenceEvent {};
        uint64_t fenceValue {};
        ComPtr<ID3D12CommandAllocator> allocator;
        std::vector<ComPtr<ID3D12GraphicsCommandList>> lists;
        uint64_t frequency {};
        UINT nextQuery {};
        bool usable {};
    };

    struct Submission
    {
        uint32_t sequence {};
        uint32_t repeat {};
        QueueTiming* queue {};
        UINT lists {};
        UINT firstPosition {};
        UINT firstQuery {};
        uint64_t fenceValue {};
        bool written {};
    };

    struct KeptSubmission
    {
        uint32_t sequence {};
        ComPtr<ID3D12CommandQueue> queue;
        std::vector<ComPtr<ID3D12CommandList>> lists;
    };

    struct RepeatPlan
    {
        uint32_t first { UINT32_MAX };
        uint32_t last {};
        uint32_t times {};
        UINT firstPosition {};
        bool done {};
    };

    struct State
    {
        std::mutex mutex;
        CreateDeviceFn createDevice {};
        std::unordered_map<void**, ExecuteCommandListsFn> originals;
        std::unordered_map<ID3D12CommandQueue*, QueueTiming> queues;
        std::vector<Submission> submissions;
        std::vector<KeptSubmission> kept;
        RepeatPlan plan;
        bool planRead {};
        uint32_t sequence {};
        uint32_t skipped {};
        HANDLE csv = INVALID_HANDLE_VALUE;
    };

    HMODULE g_self {};
    State* g_state = new State;

    std::wstring moduleDirectory()
    {
        wchar_t path[MAX_PATH] {};
        GetModuleFileNameW(g_self, path, MAX_PATH);
        std::wstring directory(path);
        return directory.substr(0, directory.find_last_of(L"\\/"));
    }

    void writeText(const char* text)
    {
        if (g_state->csv == INVALID_HANDLE_VALUE) {
            wchar_t configured[MAX_PATH] {};
            const DWORD length = GetEnvironmentVariableW(L"NGFX_REPLAY_TIMING_CSV", configured, MAX_PATH);
            const std::wstring path = length > 0 && length < MAX_PATH ? std::wstring(configured) : moduleDirectory() + L"\\replay_timing.csv";
            g_state->csv = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (g_state->csv == INVALID_HANDLE_VALUE) {
                return;
            }
            const char* header = "sequence,repeat,queue,type,lists,position,gpu_ms,start_ticks,end_ticks,frequency\n";
            DWORD written {};
            WriteFile(g_state->csv, header, static_cast<DWORD>(strlen(header)), &written, nullptr);
        }
        DWORD written {};
        WriteFile(g_state->csv, text, static_cast<DWORD>(strlen(text)), &written, nullptr);
    }

    void writeSubmission(const Submission& submission)
    {
        const QueueTiming& queue = *submission.queue;
        const uint64_t* stamps = queue.stamps + submission.firstQuery;
        char line[256];
        for (UINT index = 0; index <= submission.lists; ++index) {
            const bool span = index == submission.lists;
            const uint64_t start = stamps[span ? 0 : index];
            const uint64_t end = stamps[span ? submission.lists : index + 1];
            const double milliseconds = end >= start && queue.frequency ? static_cast<double>(end - start) * 1000.0 / static_cast<double>(queue.frequency) : -1.0;
            snprintf(line, sizeof(line), "%u,%u,%u,%d,%u,%d,%.6f,%llu,%llu,%llu\n", submission.sequence, submission.repeat, queue.id, static_cast<int>(queue.type),
                submission.lists, span ? -1 : static_cast<int>(submission.firstPosition + index), milliseconds, static_cast<unsigned long long>(start),
                static_cast<unsigned long long>(end), static_cast<unsigned long long>(queue.frequency));
            writeText(line);
        }
    }

    void drain(bool final)
    {
        for (Submission& submission : g_state->submissions) {
            if (submission.written) {
                continue;
            }
            if (!final && submission.queue->fence->GetCompletedValue() < submission.fenceValue) {
                continue;
            }
            writeSubmission(submission);
            submission.written = true;
        }
    }

    const RepeatPlan& plan()
    {
        if (!g_state->planRead) {
            g_state->planRead = true;
            char text[128] {};
            if (GetEnvironmentVariableA("NGFX_REPLAY_TIMING_REPEAT", text, sizeof(text)) > 0) {
                unsigned first {}, last {}, times {}, position {};
                if (sscanf_s(text, "%u,%u,%u,%u", &first, &last, &times, &position) >= 3 && first <= last && times > 0) {
                    g_state->plan = RepeatPlan { first, last, times, position, false };
                }
            }
        }
        return g_state->plan;
    }

    QueueTiming* timingFor(ID3D12CommandQueue* queue)
    {
        const auto found = g_state->queues.find(queue);
        if (found != g_state->queues.end()) {
            return &found->second;
        }
        QueueTiming& timing = g_state->queues[queue];
        timing.id = static_cast<uint32_t>(g_state->queues.size() - 1);
        timing.type = queue->GetDesc().Type;
        if (timing.type != D3D12_COMMAND_LIST_TYPE_DIRECT && timing.type != D3D12_COMMAND_LIST_TYPE_COMPUTE) {
            return &timing;
        }
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&timing.device)))) {
            return &timing;
        }
        const D3D12_QUERY_HEAP_DESC heapDesc { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kQueryCapacity, 0 };
        D3D12_HEAP_PROPERTIES readbackHeap {};
        readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC bufferDesc {};
        bufferDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bufferDesc.Width = static_cast<UINT64>(kQueryCapacity) * sizeof(uint64_t);
        bufferDesc.Height = 1;
        bufferDesc.DepthOrArraySize = 1;
        bufferDesc.MipLevels = 1;
        bufferDesc.SampleDesc.Count = 1;
        bufferDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        void* mapped {};
        if (FAILED(timing.device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&timing.heap)))
            || FAILED(timing.device->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &bufferDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&timing.readback)))
            || FAILED(timing.readback->Map(0, nullptr, &mapped)) || FAILED(timing.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&timing.fence)))
            || FAILED(timing.device->CreateCommandAllocator(timing.type, IID_PPV_ARGS(&timing.allocator))) || FAILED(queue->GetTimestampFrequency(&timing.frequency))) {
            return &timing;
        }
        timing.fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        timing.stamps = static_cast<const uint64_t*>(mapped);
        timing.usable = timing.fenceEvent != nullptr;
        return &timing;
    }

    ID3D12GraphicsCommandList* recordedList(QueueTiming& timing)
    {
        ComPtr<ID3D12GraphicsCommandList> list;
        if (FAILED(timing.device->CreateCommandList(0, timing.type, timing.allocator.Get(), nullptr, IID_PPV_ARGS(&list)))) {
            return nullptr;
        }
        timing.lists.push_back(list);
        return list.Get();
    }

    ID3D12CommandList* stampList(QueueTiming& timing, UINT query)
    {
        ID3D12GraphicsCommandList* list = recordedList(timing);
        if (!list) {
            return nullptr;
        }
        list->EndQuery(timing.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, query);
        return SUCCEEDED(list->Close()) ? list : nullptr;
    }

    ID3D12CommandList* resolveList(QueueTiming& timing, UINT firstQuery, UINT count)
    {
        ID3D12GraphicsCommandList* list = recordedList(timing);
        if (!list) {
            return nullptr;
        }
        list->ResolveQueryData(timing.heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, firstQuery, count, timing.readback.Get(), static_cast<UINT64>(firstQuery) * sizeof(uint64_t));
        return SUCCEEDED(list->Close()) ? list : nullptr;
    }

    ExecuteCommandListsFn forwardFor(ID3D12CommandQueue* queue)
    {
        const auto original = g_state->originals.find(*reinterpret_cast<void***>(queue));
        return original != g_state->originals.end() ? original->second : g_state->originals.begin()->second;
    }

    bool submitTimed(ID3D12CommandQueue* queue, QueueTiming& timing, UINT count, ID3D12CommandList* const* lists, uint32_t sequence, uint32_t repeat, UINT firstPosition)
    {
        if (!timing.usable || timing.nextQuery + count + 1 > kQueryCapacity) {
            return false;
        }
        const UINT first = timing.nextQuery;
        std::vector<ID3D12CommandList*> spliced;
        spliced.reserve(static_cast<size_t>(count) * 2 + 2);
        for (UINT i = 0; i < count; ++i) {
            ID3D12CommandList* stamp = stampList(timing, first + i);
            if (!stamp) {
                return false;
            }
            spliced.push_back(stamp);
            spliced.push_back(lists[i]);
        }
        ID3D12CommandList* lastStamp = stampList(timing, first + count);
        ID3D12CommandList* resolve = lastStamp ? resolveList(timing, first, count + 1) : nullptr;
        if (!resolve) {
            return false;
        }
        spliced.push_back(lastStamp);
        spliced.push_back(resolve);
        timing.nextQuery += count + 1;
        forwardFor(queue)(queue, static_cast<UINT>(spliced.size()), spliced.data());
        queue->Signal(timing.fence.Get(), ++timing.fenceValue);
        g_state->submissions.push_back(Submission { sequence, repeat, &timing, count, firstPosition, first, timing.fenceValue, false });
        return true;
    }

    void waitIdle(ID3D12CommandQueue* queue, QueueTiming& timing)
    {
        queue->Signal(timing.fence.Get(), ++timing.fenceValue);
        if (SUCCEEDED(timing.fence->SetEventOnCompletion(timing.fenceValue, timing.fenceEvent))) {
            WaitForSingleObject(timing.fenceEvent, kIdleWaitMs);
        }
    }

    void runRepeats()
    {
        const RepeatPlan& repeat = g_state->plan;
        for (KeptSubmission& kept : g_state->kept) {
            waitIdle(kept.queue.Get(), g_state->queues[kept.queue.Get()]);
        }
        for (uint32_t round = 1; round <= repeat.times; ++round) {
            for (KeptSubmission& kept : g_state->kept) {
                const UINT skip = kept.sequence == repeat.first ? (std::min)(repeat.firstPosition, static_cast<UINT>(kept.lists.size())) : 0;
                std::vector<ID3D12CommandList*> lists;
                for (size_t i = skip; i < kept.lists.size(); ++i) {
                    lists.push_back(kept.lists[i].Get());
                }
                if (!lists.empty()) {
                    submitTimed(kept.queue.Get(), g_state->queues[kept.queue.Get()], static_cast<UINT>(lists.size()), lists.data(), kept.sequence, round, skip);
                }
            }
            for (KeptSubmission& kept : g_state->kept) {
                waitIdle(kept.queue.Get(), g_state->queues[kept.queue.Get()]);
            }
        }
        g_state->plan.done = true;
        char line[96];
        snprintf(line, sizeof(line), "# repeated submissions %u..%u %u times\n", repeat.first, repeat.last, repeat.times);
        writeText(line);
    }

    void STDMETHODCALLTYPE executeCommandListsHook(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
    {
        std::unique_lock lock(g_state->mutex);
        drain(false);
        if (count == 0) {
            const ExecuteCommandListsFn forward = forwardFor(queue);
            lock.unlock();
            forward(queue, count, lists);
            return;
        }
        const uint32_t sequence = g_state->sequence++;
        QueueTiming* timing = timingFor(queue);
        if (!submitTimed(queue, *timing, count, lists, sequence, 0, 0)) {
            ++g_state->skipped;
            forwardFor(queue)(queue, count, lists);
        }
        const RepeatPlan& repeat = plan();
        if (!repeat.done && sequence >= repeat.first && sequence <= repeat.last && timing->usable) {
            KeptSubmission kept { sequence, queue, {} };
            for (UINT i = 0; i < count; ++i) {
                kept.lists.emplace_back(lists[i]);
            }
            g_state->kept.push_back(std::move(kept));
            if (sequence == repeat.last) {
                runRepeats();
            }
        }
    }

    void hookQueuesOf(ID3D12Device* device)
    {
        for (const D3D12_COMMAND_LIST_TYPE type : { D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE }) {
            D3D12_COMMAND_QUEUE_DESC desc {};
            desc.Type = type;
            ComPtr<ID3D12CommandQueue> queue;
            if (FAILED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)))) {
                continue;
            }
            void** vtable = *reinterpret_cast<void***>(queue.Get());
            std::lock_guard lock(g_state->mutex);
            if (g_state->originals.contains(vtable)) {
                continue;
            }
            g_state->originals[vtable] = reinterpret_cast<ExecuteCommandListsFn>(vtable[kExecuteCommandListsSlot]);
            DWORD protection {};
            VirtualProtect(&vtable[kExecuteCommandListsSlot], sizeof(void*), PAGE_EXECUTE_READWRITE, &protection);
            vtable[kExecuteCommandListsSlot] = reinterpret_cast<void*>(&executeCommandListsHook);
            VirtualProtect(&vtable[kExecuteCommandListsSlot], sizeof(void*), protection, &protection);
        }
    }

}

extern "C" HRESULT WINAPI ShimD3D12CreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL minimumFeatureLevel, REFIID riid, void** device)
{
    if (!g_state->createDevice) {
        const HMODULE real = LoadLibraryW((moduleDirectory() + L"\\d3d12_sys.dll").c_str());
        g_state->createDevice = real ? reinterpret_cast<CreateDeviceFn>(GetProcAddress(real, "D3D12CreateDevice")) : nullptr;
    }
    if (!g_state->createDevice) {
        return E_FAIL;
    }
    const HRESULT result = g_state->createDevice(adapter, minimumFeatureLevel, riid, device);
    if (SUCCEEDED(result) && device && *device) {
        ComPtr<ID3D12Device> created;
        if (SUCCEEDED(static_cast<IUnknown*>(*device)->QueryInterface(IID_PPV_ARGS(&created)))) {
            hookQueuesOf(created.Get());
            std::lock_guard lock(g_state->mutex);
            char line[96];
            snprintf(line, sizeof(line), "# device %p hooked, queue tables %zu\n", static_cast<void*>(created.Get()), g_state->originals.size());
            writeText(line);
        }
    }
    return result;
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = module;
        DisableThreadLibraryCalls(module);
    } else if (reason == DLL_PROCESS_DETACH) {
        const bool locked = g_state->mutex.try_lock();
        drain(true);
        char line[96];
        snprintf(line, sizeof(line), "# submissions %zu skipped %u\n", g_state->submissions.size(), g_state->skipped);
        writeText(line);
        if (g_state->csv != INVALID_HANDLE_VALUE) {
            CloseHandle(g_state->csv);
            g_state->csv = INVALID_HANDLE_VALUE;
        }
        if (locked) {
            g_state->mutex.unlock();
        }
    }
    return TRUE;
}

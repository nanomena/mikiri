#include <mach/mach.h>
#include <malloc/malloc.h>
#include <cstdint>
#include <cstdio>

extern "C" int snapshot(uint64_t* values) {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t status = task_info(mach_task_self(), TASK_VM_INFO,
                                     reinterpret_cast<task_info_t>(&info), &count);
    if (status != KERN_SUCCESS) return status;
    malloc_statistics_t stats{};
    malloc_zone_statistics(nullptr, &stats);
    values[0] = info.resident_size;
    values[1] = info.phys_footprint;
    values[2] = stats.size_in_use;
    values[3] = stats.size_allocated;
    values[4] = info.reusable;
    return 0;
}

extern "C" size_t pressure_relief() {
    return malloc_zone_pressure_relief(nullptr, 0);
}

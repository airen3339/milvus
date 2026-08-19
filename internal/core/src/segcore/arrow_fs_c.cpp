#include "segcore/arrow_fs_c.h"

#include <exception>
#include <string>

#include "common/EasyAssert.h"
#include "common/type_c.h"
#include "milvus-storage/common/extend_status.h"
#include "milvus-storage/filesystem/fs.h"
#include "storage/loon_ffi/property_singleton.h"

namespace {

CStatus
PopulateArrowFileSystemCache() {
    auto props = milvus::storage::LoonFFIPropertiesSingleton::GetInstance()
                     .GetProperties();
    if (props) {
        auto result =
            milvus_storage::FilesystemCache::getInstance().get(*props, "");
        if (!result.ok()) {
            auto error = milvus_storage::ToSegcoreError(result.status());
            return milvus::FailureCStatus(&error);
        }
    }
    return milvus::SuccessCStatus();
}

}  // namespace

CStatus
InitArrowFileSystem(CStorageConfig c_storage_config) {
    try {
        milvus::storage::LoonFFIPropertiesSingleton::GetInstance().Init(
            c_storage_config);
        return PopulateArrowFileSystemCache();
    } catch (std::exception& e) {
        return milvus::FailureCStatus(&e);
    }
}

CStatus
InitLocalArrowFileSystem(const char* root_path) {
    return InitLocalArrowFileSystemWithIops(
        root_path,
        milvus::storage::DEFAULT_STORAGE_IOPS_INITIAL_RATE,
        milvus::storage::DEFAULT_STORAGE_IOPS_MAX_RATE);
}

CStatus
InitLocalArrowFileSystemWithIops(const char* root_path,
                                 uint32_t iops_initial_rate,
                                 uint32_t iops_max_rate) {
    try {
        milvus::storage::LoonFFIPropertiesSingleton::GetInstance().InitLocal(
            root_path, iops_initial_rate, iops_max_rate);
        return PopulateArrowFileSystemCache();
    } catch (std::exception& e) {
        return milvus::FailureCStatus(&e);
    }
}

void
CleanArrowFileSystem() {
    milvus_storage::FilesystemCache::getInstance().clean();
}

#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lemon::backends::keyhole {

namespace fs = std::filesystem;

inline bool has_saved_tunes(const fs::path& file) {
    if (!fs::exists(file)) return false;
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Cannot read Keyhole tune file");
    const auto data = nlohmann::json::parse(input);
    if (!data.is_object() || !data.contains("entries") || !data["entries"].is_array())
        throw std::runtime_error("Invalid Keyhole tune file");
    return !data["entries"].empty();
}

inline bool is_attempt_marker(const fs::directory_entry& entry) {
    const auto name = entry.path().filename().generic_u8string();
    return entry.is_regular_file() && name.rfind("model-", 0) == 0 && entry.path().extension() == ".json";
}

inline bool has_tuning_state(const fs::path& file, const fs::path& attempts) {
    if (has_saved_tunes(file)) return true;
    if (!fs::exists(attempts)) return false;
    for (const auto& entry : fs::directory_iterator(attempts))
        if (is_attempt_marker(entry)) return true;
    return false;
}

class TuneFileLock {
public:
    explicit TuneFileLock(const fs::path& file) {
        fs::path lock = file;
        lock += ".lock";
        if (!lock.parent_path().empty()) fs::create_directories(lock.parent_path());
#ifdef _WIN32
        handle_ = CreateFileW(lock.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open Keyhole tune lock");
        OVERLAPPED overlap = {};
        if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &overlap)) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("Cannot lock Keyhole tune file; another process may be updating it");
        }
#else
        fd_ = open(lock.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (fd_ < 0) throw std::runtime_error("Cannot open Keyhole tune lock");
        if (flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("Cannot lock Keyhole tune file; another process may be updating it");
        }
#endif
    }

    ~TuneFileLock() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (fd_ >= 0) close(fd_);
#endif
    }
    TuneFileLock(const TuneFileLock&) = delete;
    TuneFileLock& operator=(const TuneFileLock&) = delete;

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

inline void reset_tuning_state(const fs::path& file, const fs::path& attempts) {
    TuneFileLock lock(file);
    if (fs::exists(file)) {
        has_saved_tunes(file);
        fs::remove(file);
    }
    if (fs::exists(attempts)) {
        for (const auto& entry : fs::directory_iterator(attempts))
            if (is_attempt_marker(entry)) fs::remove(entry.path());
    }
}

}  // namespace lemon::backends::keyhole

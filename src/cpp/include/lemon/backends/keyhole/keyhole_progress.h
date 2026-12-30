#pragma once

#include "lemon/models/download_progress.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace lemon::backends::keyhole {

class PullProgress {
public:
    void update(const nlohmann::json& event, DownloadProgress& progress) {
        const auto kind = event.at("event").get<std::string>();
        if (kind == "error") {
            throw std::runtime_error(event.at("message").get<std::string>());
        }
        if (kind == "start") {
            if (started_) throw std::runtime_error("Duplicate Keyhole pull start");
            const auto& files = event.at("files");
            const auto count = number(event, "file_count");
            if (!files.is_array() || count == 0 || count != files.size() ||
                count > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error("Invalid Keyhole pull file list");
            }
            for (const auto& file : files) {
                if (number(file, "index") != files_.size() + 1)
                    throw std::runtime_error("Invalid Keyhole pull file index");
                File entry{file.at("name").get<std::string>(), number(file, "bytes"),
                           number(file, "bytes_done"), 0,
                           file.at("how").get<std::string>() == "make"};
                if (entry.previous > entry.size)
                    throw std::runtime_error("Invalid Keyhole pull file size");
                entry.current = entry.previous;
                files_.push_back(std::move(entry));
            }
            progress.total_files = static_cast<int>(count);
            started_ = true;
        } else if (!started_ || finished_) {
            throw std::runtime_error("Unexpected Keyhole pull event: " + kind);
        }

        if (kind == "start" || kind == "downloading" || kind == "checking" ||
            kind == "making" || kind == "file_done" || kind == "file_failed" || kind == "done") {
            const auto total = number(event, "bytes_total");
            const auto done = number(event, "bytes_done");
            if (done > total) throw std::runtime_error("Invalid Keyhole pull byte totals");
            progress.total_download_size = total;
            progress.overall_bytes_downloaded = done;
        } else {
            throw std::runtime_error("Unknown Keyhole pull event: " + kind);
        }

        if (kind == "done") {
            if (number(event, "exit_code") != 0)
                throw std::runtime_error("Keyhole pull reported failure");
            finished_ = true;
            return;
        }

        const auto index = kind == "start" ? 1 : number(event, "index");
        if (index == 0 || index > files_.size() ||
            (kind != "start" && number(event, "file_count") != files_.size())) {
            throw std::runtime_error("Invalid Keyhole pull file index");
        }
        auto& file = files_[index - 1];
        if (kind != "start" && event.at("name").get<std::string>() != file.name)
            throw std::runtime_error("Keyhole pull file name changed");
        if (kind == "downloading") {
            file.current = number(event, "done");
            if (file.current > file.size) throw std::runtime_error("Invalid Keyhole file progress");
        } else if (kind == "file_done") {
            file.current = file.size;
        } else if (kind == "file_failed") {
            file.current = 0;
        } else if (kind == "checking" && !file.made) {
            file.current = file.size;
        }
        progress.file = file.name;
        progress.file_index = static_cast<int>(index);
        progress.bytes_downloaded = file.current;
        progress.bytes_total = file.size;
        progress.bytes_previously_downloaded = file.previous;
        progress.percent = file.size ? static_cast<int>(100.0 * file.current / file.size) : 0;
    }

    bool finished() const { return finished_; }

private:
    struct File {
        std::string name;
        size_t size;
        size_t previous;
        size_t current;
        bool made;
    };

    static size_t number(const nlohmann::json& object, const char* key) {
        const auto& value = object.at(key);
        if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
            throw std::runtime_error(std::string("Invalid Keyhole pull field: ") + key);
        const auto n = value.get<uint64_t>();
        if (n > std::numeric_limits<size_t>::max())
            throw std::runtime_error(std::string("Keyhole pull field too large: ") + key);
        return static_cast<size_t>(n);
    }

    std::vector<File> files_;
    bool started_ = false;
    bool finished_ = false;
};

}  // namespace lemon::backends::keyhole

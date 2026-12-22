#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <map>

namespace fs = std::filesystem;

// --------------------------------------------------
// CONFIGURATION
// --------------------------------------------------

constexpr unsigned MAX_THREADS = 16;

struct FileStats {
    std::string dataset;
    std::string filename;

    uint64_t documents = 0;
    uint64_t bytes = 0;
    uint64_t characters = 0;

    bool success = false;
    std::string error;
};

// --------------------------------------------------
// UTF-8 CHARACTER COUNTER
// Counts Unicode code points.
// --------------------------------------------------

uint64_t count_utf8(const uint8_t* data, int64_t length) {

    uint64_t count = 0;

    for (int64_t i = 0; i < length; ++i) {

        // UTF-8 continuation bytes start with 10xxxxxx.
        if ((data[i] & 0xC0) != 0x80) {
            ++count;
        }
    }

    return count;
}

// --------------------------------------------------
// PROCESS ONE PARQUET FILE
// --------------------------------------------------

FileStats process_file(const fs::path& path) {

    FileStats stats;

    stats.filename = path.filename().string();

    stats.dataset = path.parent_path().filename().string();

    try {

        // Open Parquet file.

        auto input_result =
            arrow::io::ReadableFile::Open(path.string());

        if (!input_result.ok()) {
            throw std::runtime_error(
                input_result.status().ToString()
            );
        }

        auto input = *input_result;

        // Open Parquet reader.

        auto reader_result = parquet::arrow::OpenFile(
            input,
            arrow::default_memory_pool()
        );

        if (!reader_result.ok()) {
            throw std::runtime_error(
                reader_result.status().ToString()
            );
        }

        auto reader = std::move(reader_result).ValueOrDie();

        // Get schema.

        std::shared_ptr<arrow::Schema> schema;

        auto schema_status = reader->GetSchema(&schema);

        if (!schema_status.ok()) {
            throw std::runtime_error(
                schema_status.ToString()
            );
        }

        int text_index = schema->GetFieldIndex("text");

        if (text_index < 0) {
            throw std::runtime_error(
                "Column 'text' not found."
            );
        }

        // Read ONLY the text column.

        std::shared_ptr<arrow::Table> table;

        auto read_status = reader->ReadTable(
            {text_index},
            &table
        );

        if (!read_status.ok()) {
            throw std::runtime_error(
                read_status.ToString()
            );
        }

        auto column = table->column(0);

        // Process all chunks.

        for (const auto& chunk : column->chunks()) {

            // Standard UTF-8 string.

            if (chunk->type_id() == arrow::Type::STRING) {

                auto array =
                    std::static_pointer_cast<arrow::StringArray>(
                        chunk
                    );

                for (int64_t i = 0; i < array->length(); ++i) {

                    if (array->IsNull(i)) {
                        continue;
                    }

                    auto view = array->GetView(i);

                    stats.bytes += view.size();

                    stats.characters += count_utf8(
                        reinterpret_cast<const uint8_t*>(
                            view.data()
                        ),
                        static_cast<int64_t>(view.size())
                    );

                    ++stats.documents;
                }
            }

            // Large UTF-8 string.

            else if (chunk->type_id() == arrow::Type::LARGE_STRING) {

                auto array =
                    std::static_pointer_cast<arrow::LargeStringArray>(
                        chunk
                    );

                for (int64_t i = 0; i < array->length(); ++i) {

                    if (array->IsNull(i)) {
                        continue;
                    }

                    auto view = array->GetView(i);

                    stats.bytes += view.size();

                    stats.characters += count_utf8(
                        reinterpret_cast<const uint8_t*>(
                            view.data()
                        ),
                        static_cast<int64_t>(view.size())
                    );

                    ++stats.documents;
                }
            }

            else {
                throw std::runtime_error(
                    "Unsupported text column type: " +
                    chunk->type()->ToString()
                );
            }
        }

        stats.success = true;

    }
    catch (const std::exception& e) {

        stats.error = e.what();
        stats.success = false;
    }

    return stats;
}

// --------------------------------------------------
// FORMAT NUMBERS
// --------------------------------------------------

std::string format_number(uint64_t value) {

    std::string s = std::to_string(value);

    int pos = static_cast<int>(s.size()) - 3;

    while (pos > 0) {
        s.insert(pos, ",");
        pos -= 3;
    }

    return s;
}

// --------------------------------------------------
// MAIN
// --------------------------------------------------

int main(int argc, char* argv[]) {

    std::cout << "\n";
    std::cout << "============================================\n";
    std::cout << "       PARQUET DATASET CHARACTER COUNTER\n";
    std::cout << "============================================\n";

    // Root directory.

    fs::path root =
        argc > 1
        ? fs::path(argv[1])
        : fs::current_path();

    if (!fs::exists(root) || !fs::is_directory(root)) {

        std::cerr << "Invalid directory: "
                  << root << "\n";

        return 1;
    }

    // Find all Parquet files.

    std::vector<fs::path> files;

    for (const auto& entry :
         fs::recursive_directory_iterator(root)) {

        if (!entry.is_regular_file()) {
            continue;
        }

        if (entry.path().extension() == ".parquet") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    if (files.empty()) {

        std::cout << "No Parquet files found.\n";

        return 0;
    }

    std::cout << "Root: " << root << "\n";
    std::cout << "Files found: " << files.size() << "\n";

    unsigned thread_count = std::min(
        static_cast<unsigned>(files.size()),
        MAX_THREADS
    );

    std::cout << "Worker threads: "
              << thread_count << "\n\n";

    // Shared state.

    std::atomic<size_t> next_file{0};

    std::atomic<size_t> completed{0};

    std::mutex output_mutex;

    std::vector<FileStats> results(files.size());

    // Worker function.

    auto worker = [&]() {

        while (true) {

            size_t index = next_file.fetch_add(1);

            if (index >= files.size()) {
                break;
            }

            results[index] = process_file(files[index]);

            size_t done = ++completed;

            std::lock_guard<std::mutex> lock(output_mutex);

            const auto& result = results[index];

            std::cout
                << "["
                << done << "/" << files.size()
                << "] "
                << files[index].string();

            if (result.success) {

                std::cout
                    << " | "
                    << format_number(result.characters)
                    << " characters";

            } else {

                std::cout
                    << " | ERROR: "
                    << result.error;
            }

            std::cout << "\n";
        }
    };

    // Launch workers.

    std::vector<std::thread> threads;

    for (unsigned i = 0; i < thread_count; ++i) {
        threads.emplace_back(worker);
    }

    for (auto& thread : threads) {
        thread.join();
    }

    // Aggregate results by dataset.

    struct DatasetStats {
        uint64_t documents = 0;
        uint64_t bytes = 0;
        uint64_t characters = 0;
        uint64_t files = 0;
        uint64_t failed = 0;
    };

    std::map<std::string, DatasetStats> datasets;

    DatasetStats total;

    for (const auto& result : results) {

        auto& d = datasets[result.dataset];

        if (!result.success) {

            ++d.failed;
            ++total.failed;

            continue;
        }

        ++d.files;
        ++total.files;

        d.documents += result.documents;
        d.bytes += result.bytes;
        d.characters += result.characters;

        total.documents += result.documents;
        total.bytes += result.bytes;
        total.characters += result.characters;
    }

    // Final report.

    std::cout << "\n\n";
    std::cout << "============================================\n";
    std::cout << "               FINAL REPORT\n";
    std::cout << "============================================\n";

    for (const auto& [name, d] : datasets) {

        std::cout << "\n[" << name << "]\n";

        std::cout
            << "Files:       "
            << d.files << "\n";

        std::cout
            << "Failed:      "
            << d.failed << "\n";

        std::cout
            << "Documents:   "
            << format_number(d.documents) << "\n";

        std::cout
            << "Bytes:       "
            << format_number(d.bytes) << "\n";

        std::cout
            << "Characters:  "
            << format_number(d.characters) << "\n";

        if (d.documents > 0) {

            double average =
                static_cast<double>(d.characters) /
                d.documents;

            std::cout
                << "Avg chars/document: "
                << std::fixed
                << std::setprecision(2)
                << average << "\n";
        }
    }

    std::cout << "\n";
    std::cout << "============================================\n";
    std::cout << "                 TOTAL\n";
    std::cout << "============================================\n";

    std::cout
        << "Files:       "
        << total.files << "\n";

    std::cout
        << "Failed:      "
        << total.failed << "\n";

    std::cout
        << "Documents:   "
        << format_number(total.documents) << "\n";

    std::cout
        << "Bytes:       "
        << format_number(total.bytes) << "\n";

    std::cout
        << "Characters:  "
        << format_number(total.characters) << "\n";

    if (total.documents > 0) {

        std::cout
            << "Avg chars/document: "
            << std::fixed
            << std::setprecision(2)
            << static_cast<double>(total.characters) /
               total.documents
            << "\n";
    }

    std::cout << "============================================\n";

    return total.failed > 0 ? 2 : 0;
}
